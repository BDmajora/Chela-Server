#pragma once
// MemAvailable at the kernel's full watermark boost (Linux).
//
// MemAvailable (mm/show_mem.c, si_mem_available) keeps back min(file LRU / 2, wmark_low) of the page cache and
// min(reclaimable / 2, wmark_low) of the reclaimable kernel memory, where wmark_low is the sum over the zones of
// low_wmark_pages(zone) = _watermark[WMARK_LOW] + watermark_boost (include/linux/mmzone.h). The kernel raises a
// zone's boost by a pageblock whenever an allocation falls back to another migratetype (mm/page_alloc.c,
// boost_watermark), up to max(pageblock, high watermark * vm.watermark_boost_factor / 10000), and kswapd takes it
// back once the zone is balanced. So MemAvailable falls and rises by up to that much with nothing allocated or
// freed, and large allocations into a nearly full DRAM are what raise the boost (on a DGX Spark (GB10) the Normal
// zone's largest boost is 437 MiB and MemAvailable moves by about 560 MiB between no boost and the largest).
//
// Whoever fills the DRAM up to a floor measured on MemAvailable must not take what the boost can withdraw: memory
// taken while the boost is low leaves MemAvailable under the floor when the boost comes back. headroom() is how far
// MemAvailable can still fall that way: what si_mem_available keeps back at every zone's largest boost less what it
// keeps back now, from the same /proc/meminfo and /proc/zoneinfo (/proc/zoneinfo prints min, low and high with the
// boost added). 0 when every zone is at its largest boost, when vm.watermark_boost_factor is 0, or when a text is
// missing a field.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>

namespace ssd_memory_boost {

// "key: value kB" in /proc/meminfo, in bytes ("key: value" without a unit as is).
inline bool meminfo_field(const std::string & text, const char * key, uint64_t & value) {
    const size_t length = std::strlen(key);
    for (size_t at = 0; at < text.size();) {
        const size_t end = std::min(text.find('\n', at), text.size());
        if (end - at > length && !text.compare(at, length, key) && text[at + length] == ':') {
            size_t begin = at + length + 1;
            while (begin < end && (text[begin] == ' ' || text[begin] == '\t')) { ++begin; }
            if (begin == end || text[begin] < '0' || text[begin] > '9') { return false; }
            value = 0;
            for (; begin < end && text[begin] >= '0' && text[begin] <= '9'; ++begin) {
                if (value > (UINT64_MAX - 9) / 10) { return false; }
                value = value * 10 + uint64_t(text[begin] - '0');
            }
            if (!text.compare(begin, 3, " kB")) {
                if (value > UINT64_MAX / 1024) { return false; }
                value *= 1024;
            }
            return true;
        }
        at = end + 1;
    }
    return false;
}

// Bytes MemAvailable can still fall by as every zone's watermark boost grows to its largest, plus the
// unmovable-allocation reserves that Linux's si_mem_available() omits:
//  - CmaFree: NR_FREE_CMA_PAGES is counted inside NR_FREE_PAGES (and thus MemAvailable), yet unmovable
//    allocations (GFP_KERNEL, vmalloc, page tables, GPU VM/HMM driver tables) cannot allocate from CMA
//    (__zone_watermark_unusable_free without ALLOC_CMA).
//  - Boosted min-watermark excess: calculate_totalreserve_pages() deducts each zone's unboosted WMARK_HIGH
//    (high_base), whereas zone_watermark_ok() enforces min_wmark_pages = min_base + watermark_boost at OOM.
//    With vm.watermark_boost_factor = 15000 (largest = 1.5 * high_base), min_base + largest exceeds high_base
//    even when file cache is empty and boost is already maxed out.
namespace detail {

inline bool parse_boost_factor(const std::string & boost_factor, uint64_t & factor) {
    factor = 0;
    size_t at = boost_factor.find_first_of("0123456789");
    if (at == std::string::npos) { return false; }
    for (; at < boost_factor.size() && boost_factor[at] >= '0' && boost_factor[at] <= '9'; ++at) {
        if (factor > (UINT64_MAX - 9) / 10) { return false; }
        factor = factor * 10 + uint64_t(boost_factor[at] - '0');
    }
    return true;
}

struct zone_watermarks {
    uint64_t low_now = 0;
    uint64_t low_full = 0;
    uint64_t min_excess = 0;
};

inline zone_watermarks scan_zones(const std::string & zoneinfo, uint64_t factor, uint64_t pageblock) {
    zone_watermarks out;
    uint64_t boost = 0, min_w = 0, low = 0, high = 0, managed = 0;
    bool zone = false, has_boost = false, has_min = false;
    auto close_zone = [&] {
        if (!zone) { return; }
        uint64_t largest = boost;
        if (has_boost && low >= boost && high >= boost && managed >= 4 * pageblock) {
            const uint64_t high_base = high - boost;
            if (factor) {
                const uint64_t scaled = high_base / 10000 * factor + high_base % 10000 * factor / 10000;
                if (scaled) { largest = std::max(largest, std::max(pageblock, scaled)); }
            }
            if (has_min && min_w >= boost) {
                const uint64_t min_base = min_w - boost;
                const uint64_t min_full = min_base > UINT64_MAX - largest ? UINT64_MAX : min_base + largest;
                if (min_full > high_base) {
                    const uint64_t delta = min_full - high_base;
                    out.min_excess = delta > UINT64_MAX - out.min_excess ? UINT64_MAX : out.min_excess + delta;
                }
            }
        }
        out.low_now += low;
        out.low_full += low - std::min(low, boost) + largest;
        boost = min_w = low = high = managed = 0;
        has_boost = has_min = false;
    };
    for (size_t at = 0; at < zoneinfo.size();) {
        const size_t end = std::min(zoneinfo.find('\n', at), zoneinfo.size());
        size_t begin = at;
        while (begin < end && zoneinfo[begin] == ' ') { ++begin; }
        size_t word = begin;
        while (word < end && zoneinfo[word] != ' ') { ++word; }
        const std::string key = zoneinfo.substr(begin, word - begin);
        if (!zoneinfo.compare(at, 4, "Node")) {
            close_zone();
            zone = true;
        } else if (zone && (key == "boost" || key == "min" || key == "low" || key == "high" || key == "managed")) {
            while (word < end && zoneinfo[word] == ' ') { ++word; }
            uint64_t value = 0;
            for (; word < end && zoneinfo[word] >= '0' && zoneinfo[word] <= '9'; ++word) { value = value * 10 + uint64_t(zoneinfo[word] - '0'); }
            if (key == "boost") { boost = value; has_boost = true; }
            else if (key == "min") { min_w = value; has_min = true; }
            else if (key == "low") { low = value; }
            else if (key == "high") { high = value; }
            else { managed = value; }
        }
        at = end + 1;
    }
    close_zone();
    return out;
}

} // namespace detail

// Free CMA bytes counted in /proc/meminfo MemAvailable that unmovable allocations cannot use.
inline uint64_t cma_free(const std::string & meminfo) {
    uint64_t value = 0;
    return meminfo_field(meminfo, "CmaFree", value) ? value : 0;
}

// Excess of every zone's full-boost OOM watermark (min_base + largest_boost) above the unboosted high
// watermark already subtracted by si_mem_available()'s totalreserve_pages. Invariant to the current boost.
inline uint64_t min_watermark_excess(const std::string & meminfo, const std::string & zoneinfo,
                                     const std::string & boost_factor, uint64_t page_size) {
    uint64_t factor = 0, hugepage = 0, hugepages = 0;
    if (!page_size || zoneinfo.empty() || !detail::parse_boost_factor(boost_factor, factor)) { return 0; }
    if (meminfo_field(meminfo, "HugePages_Total", hugepages) && hugepages) { return 0; }
    const uint64_t pageblock = meminfo_field(meminfo, "Hugepagesize", hugepage) ? hugepage / page_size : 0;
    const detail::zone_watermarks w = detail::scan_zones(zoneinfo, factor, pageblock);
    return w.min_excess > UINT64_MAX / page_size ? UINT64_MAX : w.min_excess * page_size;
}

// Bytes MemAvailable can still fall by as every zone's watermark boost grows to its largest. meminfo and zoneinfo
// are the texts of /proc/meminfo and /proc/zoneinfo, boost_factor the text of /proc/sys/vm/watermark_boost_factor.
inline uint64_t headroom(const std::string & meminfo, const std::string & zoneinfo, const std::string & boost_factor,
                         uint64_t page_size) {
    uint64_t factor = 0, active = 0, inactive = 0, reclaimable = 0, hugepage = 0, hugepages = 0;
    if (!detail::parse_boost_factor(boost_factor, factor)) { return 0; }
    if (!factor || !page_size || !meminfo_field(meminfo, "Active(file)", active) ||
            !meminfo_field(meminfo, "Inactive(file)", inactive)) { return 0; }
    // KReclaimable = the reclaimable slab and NR_KERNEL_MISC_RECLAIMABLE; SReclaimable alone before Linux 4.20
    if (!meminfo_field(meminfo, "KReclaimable", reclaimable) && !meminfo_field(meminfo, "SReclaimable", reclaimable)) {
        return 0;
    }
    // hugetlbfs pools do not count in MemAvailable's terms; the pageblock is a PMD (Hugepagesize) where there is one
    if (meminfo_field(meminfo, "HugePages_Total", hugepages) && hugepages) { return 0; }
    const uint64_t pageblock = meminfo_field(meminfo, "Hugepagesize", hugepage) ? hugepage / page_size : 0;
    const detail::zone_watermarks w = detail::scan_zones(zoneinfo, factor, pageblock);
    if (w.low_full <= w.low_now) { return 0; }
    const uint64_t file = (active + inactive) / page_size, kernel = reclaimable / page_size;
    auto kept = [&](uint64_t wmark_low) { return std::min(file / 2, wmark_low) + std::min(kernel / 2, wmark_low); };
    return (kept(w.low_full) - kept(w.low_now)) * page_size;
}

} // namespace ssd_memory_boost
