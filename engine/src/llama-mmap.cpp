#include "llama-mmap.h"

#include "llama-impl.h"

#include "ggml.h"

#include <cstring>
#include <climits>
#include <cstdint>
#include <stdexcept>
#include <system_error>
#include <cerrno>
#include <algorithm>
#include <cstdlib>
#include <mutex>
#include <condition_variable>
#include <deque>
#include <thread>
#include <utility>
#include <vector>

#ifdef __has_include
    #if __has_include(<unistd.h>)
        #include <unistd.h>
        #include <fcntl.h>
        #include <sys/stat.h>
        #if defined(_POSIX_MAPPED_FILES)
            #include <sys/mman.h>
        #endif
        #if defined(_POSIX_MEMLOCK_RANGE)
            #include <sys/resource.h>
        #endif
    #endif
#endif

#if defined(_WIN32)
    #define WIN32_LEAN_AND_MEAN
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <windows.h>
    #ifndef PATH_MAX
        #define PATH_MAX MAX_PATH
    #endif
    #include <io.h>
    #include <malloc.h>
#endif

#if defined(__APPLE__)
#include <TargetConditionals.h>
#endif

// TODO: consider moving to llama-impl.h if needed in more places
#if defined(_WIN32)
static std::string llama_format_win_err(DWORD err) {
    LPSTR buf;
    size_t size = FormatMessageA(FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
                                 NULL, err, MAKELANGID(LANG_NEUTRAL, SUBLANG_DEFAULT), (LPSTR)&buf, 0, NULL);
    if (!size) {
        return "FormatMessageA failed";
    }
    std::string ret(buf, size);
    LocalFree(buf);
    return ret;
}
#endif

// llama_file

struct llama_file::impl {
    enum class direct_read_status {
        ok,
        fallback_bounce,
    };

#if defined(_WIN32)
    HANDLE fp_win32 = INVALID_HANDLE_VALUE;
    HANDLE h_direct = INVALID_HANDLE_VALUE;
    mutable size_t direct_pos = 0;

    static std::string GetErrorMessageWin32(DWORD error_code) {
        std::string ret;
        LPSTR lpMsgBuf = NULL;
        DWORD bufLen = FormatMessageA(FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
                                    NULL, error_code, MAKELANGID(LANG_NEUTRAL, SUBLANG_DEFAULT), (LPSTR)&lpMsgBuf, 0, NULL);
        if (!bufLen) {
            ret = format("Win32 error code: %lx", error_code);
        } else {
            ret = lpMsgBuf;
            LocalFree(lpMsgBuf);
        }

        return ret;
    }

    static bool is_direct_buf_err(DWORD err) {
        if (err == ERROR_INVALID_PARAMETER || err == ERROR_INVALID_USER_BUFFER || err == ERROR_NOACCESS) {
            return true;
        }
#ifdef ERROR_OFFSET_ALIGNMENT_VIOLATION
        if (err == ERROR_OFFSET_ALIGNMENT_VIOLATION) {
            return true;
        }
#endif
        return false;
    }

    bool init_direct(const char * fname) {
        const int wlen = MultiByteToWideChar(CP_UTF8, 0, fname, -1, NULL, 0);
        if (wlen <= 0) {
            return false;
        }
        std::wstring wpath(static_cast<size_t>(wlen), L'\0');
        if (MultiByteToWideChar(CP_UTF8, 0, fname, -1, wpath.data(), wlen) <= 0) {
            return false;
        }

        HANDLE h = CreateFileW(
            wpath.c_str(),
            GENERIC_READ,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            NULL,
            OPEN_EXISTING,
            FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED,
            NULL);
        if (h == INVALID_HANDLE_VALUE) {
            LLAMA_LOG_WARN("Failed to open file '%s' for direct I/O: %s. Falling back to buffered I/O\n",
                           fname, GetErrorMessageWin32(GetLastError()).c_str());
            return false;
        }

        LARGE_INTEGER file_size{};
        if (!GetFileSizeEx(h, &file_size) || file_size.QuadPart < 0) {
            const DWORD err = GetLastError();
            CloseHandle(h);
            LLAMA_LOG_WARN("Failed to query size for direct I/O file '%s': %s. Falling back to buffered I/O\n",
                           fname, GetErrorMessageWin32(err).c_str());
            return false;
        }

        size_t sector = 4096;
#if _WIN32_WINNT >= 0x0602
        FILE_STORAGE_INFO storage_info{};
        if (GetFileInformationByHandleEx(h, FileStorageInfo, &storage_info, sizeof(storage_info))) {
            const size_t reported = std::max<size_t>(
                storage_info.LogicalBytesPerSector,
                storage_info.PhysicalBytesPerSectorForAtomicity);
            if (reported > sector && (reported & (reported - 1)) == 0 && reported <= 65536) {
                sector = reported;
            }
        }
#endif
        h_direct = h;
        fp_win32 = h;
        fp = nullptr;
        size = static_cast<size_t>(file_size.QuadPart);
        alignment = sector;
        direct_pos = 0;
        return true;
    }

    impl(const char * fname, const char * mode, const bool use_direct_io = false) {
        if (use_direct_io && std::strcmp(mode, "rb") == 0) {
            if (init_direct(fname)) {
                return;
            }
        }
        fp = ggml_fopen(fname, mode);
        if (fp == NULL) {
            throw std::runtime_error(format("failed to open %s: %s", fname, strerror(errno)));
        }
        fp_win32 = (HANDLE) _get_osfhandle(_fileno(fp));
        seek(0, SEEK_END);
        size = tell();
        seek(0, SEEK_SET);
    }

    impl(FILE * file) : owns_fp(false) {
        fp = file;
        fp_win32 = (HANDLE) _get_osfhandle(_fileno(fp));
        seek(0, SEEK_END);
        size = tell();
        seek(0, SEEK_SET);
    }

    size_t tell() const {
        if (h_direct != INVALID_HANDLE_VALUE) {
            return direct_pos;
        }
        LARGE_INTEGER li;
        li.QuadPart = 0;
        BOOL ret = SetFilePointerEx(fp_win32, li, &li, FILE_CURRENT);
        if (!ret) {
            throw std::runtime_error(format("read error: %s", GetErrorMessageWin32(GetLastError()).c_str()));
        }

        return li.QuadPart;
    }

    void seek(size_t offset, int whence) const {
        static_assert(SEEK_SET == FILE_BEGIN, "SEEK_SET != FILE_BEGIN");
        static_assert(SEEK_CUR == FILE_CURRENT, "SEEK_CUR != FILE_CURRENT");
        static_assert(SEEK_END == FILE_END, "SEEK_END != FILE_END");

        if (h_direct != INVALID_HANDLE_VALUE) {
            int64_t next = 0;
            if (whence == SEEK_SET) {
                next = static_cast<int64_t>(offset);
            } else if (whence == SEEK_CUR) {
                next = static_cast<int64_t>(direct_pos) + static_cast<int64_t>(offset);
            } else if (whence == SEEK_END) {
                next = static_cast<int64_t>(size) + static_cast<int64_t>(offset);
            } else {
                throw std::runtime_error("seek error: invalid whence");
            }
            if (next < 0) {
                throw std::runtime_error("seek error: negative offset");
            }
            direct_pos = static_cast<size_t>(next);
            return;
        }

        LARGE_INTEGER li;
        li.QuadPart = offset;
        BOOL ret = SetFilePointerEx(fp_win32, li, NULL, whence);
        if (!ret) {
            throw std::runtime_error(format("read error: %s", GetErrorMessageWin32(GetLastError()).c_str()));
        }
    }

    direct_read_status read_direct_aligned_win(void * aligned_ptr, size_t aligned_offset, size_t aligned_len, bool allow_bounce_fallback) const {
        if (aligned_len == 0) {
            return direct_read_status::ok;
        }
        if (aligned_offset >= size) {
            throw std::runtime_error("unexpectedly reached end of file");
        }
        struct scoped_event {
            HANDLE h = CreateEventW(NULL, TRUE, FALSE, NULL);
            ~scoped_event() {
                if (h != NULL) {
                    CloseHandle(h);
                }
            }
        } ev;
        if (ev.h == NULL) {
            throw std::runtime_error(format("CreateEventW failed: %s", GetErrorMessageWin32(GetLastError()).c_str()));
        }

        const size_t expected_valid = std::min(aligned_len, size - aligned_offset);
        size_t bytes_read = 0;
        while (bytes_read < expected_valid) {
            const size_t remaining_aligned = aligned_len - bytes_read;
            const DWORD chunk_size = static_cast<DWORD>(std::min<size_t>(remaining_aligned, 64 * 1024 * 1024));
            OVERLAPPED ov{};
            const uint64_t pos = static_cast<uint64_t>(aligned_offset + bytes_read);
            ov.Offset = static_cast<DWORD>(pos & 0xFFFFFFFFULL);
            ov.OffsetHigh = static_cast<DWORD>(pos >> 32);
            ov.hEvent = ev.h;
            ResetEvent(ev.h);

            BOOL ok = ReadFile(h_direct, reinterpret_cast<char *>(aligned_ptr) + bytes_read, chunk_size, NULL, &ov);
            DWORD chunk_read = 0;
            if (!ok) {
                DWORD err = GetLastError();
                if (err == ERROR_IO_PENDING) {
                    if (!GetOverlappedResult(h_direct, &ov, &chunk_read, TRUE)) {
                        err = GetLastError();
                        if (err == ERROR_HANDLE_EOF && bytes_read >= expected_valid) {
                            break;
                        }
                        if (allow_bounce_fallback && bytes_read == 0 && is_direct_buf_err(err)) {
                            return direct_read_status::fallback_bounce;
                        }
                        throw std::runtime_error(format("read error: %s", GetErrorMessageWin32(err).c_str()));
                    }
                } else if (err == ERROR_HANDLE_EOF && bytes_read >= expected_valid) {
                    break;
                } else {
                    if (allow_bounce_fallback && bytes_read == 0 && is_direct_buf_err(err)) {
                        return direct_read_status::fallback_bounce;
                    }
                    throw std::runtime_error(format("read error: %s", GetErrorMessageWin32(err).c_str()));
                }
            } else {
                if (!GetOverlappedResult(h_direct, &ov, &chunk_read, TRUE)) {
                    const DWORD err = GetLastError();
                    if (err == ERROR_HANDLE_EOF && bytes_read >= expected_valid) {
                        break;
                    }
                    throw std::runtime_error(format("read error: %s", GetErrorMessageWin32(err).c_str()));
                }
            }

            if (chunk_read == 0) {
                break;
            }
            bytes_read += chunk_read;
            if (bytes_read >= expected_valid) {
                break;
            }
            if ((chunk_read & (alignment - 1)) != 0) {
                throw std::runtime_error("unexpected unaligned short read in direct I/O");
            }
        }

        if (bytes_read < expected_valid) {
            throw std::runtime_error("unexpectedly reached end of file");
        }
        if (bytes_read < aligned_len) {
            std::memset(reinterpret_cast<char *>(aligned_ptr) + bytes_read, 0, aligned_len - bytes_read);
        }
        return direct_read_status::ok;
    }

    void read_raw_at(void * ptr, size_t offset, size_t len, void * scratch = nullptr, size_t scratch_size = 0) {
        if (len == 0) {
            return;
        }
        if (offset > size || len > size - offset) {
            throw std::runtime_error("unexpectedly reached end of file");
        }
        if (h_direct != INVALID_HANDLE_VALUE) {
            const size_t mask = alignment - 1;
            const bool ptr_aligned = (reinterpret_cast<uintptr_t>(ptr) & mask) == 0;
            const bool off_aligned = (offset & mask) == 0;
            const bool len_aligned = (len & mask) == 0;

            if (ptr_aligned && off_aligned && len_aligned) {
                if (read_direct_aligned_win(ptr, offset, len, /*allow_bounce_fallback=*/ true) == direct_read_status::ok) {
                    return;
                }
            }

            const size_t aligned_offset = offset & ~mask;
            const size_t aligned_end = (offset + len + mask) & ~mask;
            const size_t aligned_len = aligned_end - aligned_offset;

            struct aligned_win_deleter {
                void operator()(void * p) const { _aligned_free(p); }
            };
            std::unique_ptr<void, aligned_win_deleter> owned_bounce;
            void * bounce = nullptr;
            size_t bounce_cap = 0;

            if (scratch != nullptr && scratch != ptr && scratch_size >= 2 * alignment && (reinterpret_cast<uintptr_t>(scratch) & mask) == 0) {
                bounce = scratch;
                bounce_cap = scratch_size & ~mask;
            } else {
                bounce_cap = std::min<size_t>(aligned_len, 4 * 1024 * 1024);
                bounce_cap = std::max<size_t>(alignment, (bounce_cap + mask) & ~mask);
                if (bounce_cap < 2 * alignment && aligned_len >= 2 * alignment) {
                    bounce_cap = 2 * alignment;
                }
                void * raw = _aligned_malloc(bounce_cap, alignment);
                if (!raw) {
                    throw std::runtime_error("failed to allocate aligned direct I/O bounce buffer");
                }
                owned_bounce.reset(raw);
                bounce = raw;
            }

            size_t copied = 0;
            while (copied < len) {
                const size_t cur_off = offset + copied;
                const size_t win_aligned = cur_off & ~mask;
                const size_t lead_pad = cur_off - win_aligned;
                const size_t max_payload = bounce_cap - lead_pad;
                const size_t payload = std::min(len - copied, max_payload);
                const size_t win_aligned_len = (lead_pad + payload + mask) & ~mask;

                read_direct_aligned_win(bounce, win_aligned, win_aligned_len, /*allow_bounce_fallback=*/ false);
                std::memcpy(reinterpret_cast<uint8_t *>(ptr) + copied,
                            reinterpret_cast<const uint8_t *>(bounce) + lead_pad,
                            payload);
                copied += payload;
            }
            return;
        }
        seek(offset, SEEK_SET);
        read_raw(ptr, len);
    }

    void read_raw(void * ptr, size_t len) {
        if (len == 0) {
            return;
        }
        if (h_direct != INVALID_HANDLE_VALUE) {
            read_raw_at(ptr, direct_pos, len);
            direct_pos += len;
            return;
        }
        size_t bytes_read = 0;
        while (bytes_read < len) {
            size_t chunk_size = std::min<size_t>(len - bytes_read, 64*1024*1024);
            DWORD chunk_read = 0;
            BOOL result = ReadFile(fp_win32, reinterpret_cast<char*>(ptr) + bytes_read, chunk_size, &chunk_read, NULL);
            if (!result) {
                throw std::runtime_error(format("read error: %s", GetErrorMessageWin32(GetLastError()).c_str()));
            }
            if (chunk_read < chunk_size || chunk_read == 0) {
                throw std::runtime_error("unexpectedly reached end of file");
            }

            bytes_read += chunk_read;
        }
    }

    void read_raw_unsafe(void * ptr, size_t len) {
        if (len == 0) {
            return;
        }
        if (h_direct != INVALID_HANDLE_VALUE) {
            const size_t mask = alignment - 1;
            const bool ptr_aligned = (reinterpret_cast<uintptr_t>(ptr) & mask) == 0;
            const bool off_aligned = (direct_pos & mask) == 0;
            const bool len_aligned = (len & mask) == 0;
            if (direct_pos >= size) {
                throw std::runtime_error("unexpectedly reached end of file");
            }
            const size_t valid = std::min(len, size - direct_pos);
            if (ptr_aligned && off_aligned && len_aligned) {
                if (read_direct_aligned_win(ptr, direct_pos, len, /*allow_bounce_fallback=*/ true) == direct_read_status::ok) {
                    direct_pos += valid;
                    return;
                }
            }
            read_raw_at(ptr, direct_pos, valid);
            if (valid < len) {
                std::memset(reinterpret_cast<char *>(ptr) + valid, 0, len - valid);
            }
            direct_pos += valid;
            return;
        }
        read_raw(ptr, len);
    }

    uint32_t read_u32() {
        uint32_t val;
        read_raw(&val, sizeof(val));
        return val;
    }

    void write_raw(const void * ptr, size_t len) const {
        size_t bytes_written = 0;
        while (bytes_written < len) {
            size_t chunk_size = std::min<size_t>(len - bytes_written, 64*1024*1024);
            DWORD chunk_written = 0;
            BOOL result = WriteFile(fp_win32, reinterpret_cast<char const*>(ptr) + bytes_written, chunk_size, &chunk_written, NULL);
            if (!result) {
                throw std::runtime_error(format("write error: %s", GetErrorMessageWin32(GetLastError()).c_str()));
            }
            if (chunk_written < chunk_size || chunk_written == 0) {
                throw std::runtime_error("unexpectedly failed to write bytes");
            }

            bytes_written += chunk_written;
        }
    }

    void write_u32(uint32_t val) const {
        write_raw(&val, sizeof(val));
    }

    bool has_direct_io() const {
        return h_direct != INVALID_HANDLE_VALUE;
    }

    bool supports_concurrent_read() const {
        return h_direct != INVALID_HANDLE_VALUE;
    }

    ~impl() {
        if (h_direct != INVALID_HANDLE_VALUE) {
            CloseHandle(h_direct);
        } else if (fp && owns_fp) {
            std::fclose(fp);
        }
    }
#else
    impl(const char * fname, const char * mode, [[maybe_unused]] const bool use_direct_io = false) : fname(fname) {
#if defined(__linux__) || defined(__APPLE__)
        // Try unbuffered I/O for read only
        if (use_direct_io && std::strcmp(mode, "rb") == 0) {
            if (init_fd()) {
                return;
            }
            LLAMA_LOG_WARN("Failed to open file '%s' with error: %s. Falling back to buffered I/O",
                           fname, strerror(errno));
        }
#endif
        init_fp(mode);
    }

#if defined(__linux__)
    bool init_fd() {
        fd = open(fname.c_str(), O_RDONLY | O_DIRECT);

        if (fd != -1) {
            struct stat file_stats{};
            if (fstat(fd, &file_stats) != 0) {
                const int err = errno;
                close(fd);
                fd = -1;
                errno = err;
                return false;
            }

            size = file_stats.st_size;
            size_t blk = file_stats.st_blksize > 0 ? static_cast<size_t>(file_stats.st_blksize) : 4096;
            if ((blk & (blk - 1)) != 0 || blk < 512) {
                blk = 4096;
            }
            alignment = blk;

            off_t ret = lseek(fd, 0, SEEK_SET);
            if (ret == -1) {
                throw std::runtime_error(format("seek error: %s", strerror(errno)));
            }
            return true;
        }
        return false;
    }
#elif defined(__APPLE__)
    bool init_fd() {
        fd = open(fname.c_str(), O_RDONLY);
        if (fd != -1) {
            if (fcntl(fd, F_NOCACHE, 1) == -1) {
                const int err = errno;
                close(fd);
                fd = -1;
                errno = err;
                return false;
            }
            struct stat file_stats{};
            if (fstat(fd, &file_stats) != 0) {
                const int err = errno;
                close(fd);
                fd = -1;
                errno = err;
                return false;
            }
            size = file_stats.st_size;
            alignment = 1; // F_NOCACHE has no alignment requirement
            return true;
        }
        return false;
    }
#endif

    void init_fp(const char * mode) {
        fp = ggml_fopen(fname.c_str(), mode);
        if (fp == NULL) {
            throw std::runtime_error(format("failed to open %s: %s", fname.c_str(), strerror(errno)));
        }
        seek(0, SEEK_END);
        size = tell();
        seek(0, SEEK_SET);
    }

    impl(FILE * file) : fname("(file*)"), owns_fp(false) {
        fp = file;
        seek(0, SEEK_END);
        size = tell();
        seek(0, SEEK_SET);
    }

    size_t tell() const {
        if (fd == -1) {
            long ret = std::ftell(fp);
            if (ret == -1) {
                throw std::runtime_error(format("ftell error: %s", strerror(errno)));
            }

            return (size_t) ret;
        }

        off_t pos = lseek(fd, 0, SEEK_CUR);
        if (pos == -1) {
            throw std::runtime_error(format("lseek error: %s", strerror(errno)));
        }
        return (size_t) pos;
    }

    void seek(size_t offset, int whence) const {
        off_t ret = 0;
        if (fd == -1) {
            ret = std::fseek(fp, (long) offset, whence);
        } else {
            ret = lseek(fd, offset, whence);
        }
        if (ret == -1) {
            throw std::runtime_error(format("seek error: %s", strerror(errno)));
        }
    }

    void read_raw_unsafe(void * ptr, size_t len) {
        if (len == 0) {
            return;
        }
        errno = 0;
        if (fd == -1) {
            const size_t curr_off = tell();
            const size_t to_read = std::min(len, size - curr_off);

            std::size_t ret = std::fread(ptr, to_read, 1, fp);
            if (ferror(fp)) {
                throw std::runtime_error(format("read error: %s", strerror(errno)));
            }
            if (to_read > 0 && ret != 1) {
                throw std::runtime_error("unexpectedly reached end of file");
            }
        } else {
            const size_t start_off = tell();
            const size_t expected_valid = start_off < size ? std::min(len, size - start_off) : 0;
            size_t bytes_read = 0;
            while (bytes_read < expected_valid) {
                const size_t to_read = std::min<size_t>(len - bytes_read, 64 * 1024 * 1024);
                ssize_t ret = ::read(fd, reinterpret_cast<char *>(ptr) + bytes_read, to_read);

                if (ret == -1) {
                    if (errno == EINTR) {
                        continue;  // Interrupted by signal, retry
                    }
                    // Fallback to std::fread in case the DMA controller cannot access the buffer
                    if (errno == EFAULT || errno == EINVAL) {
                        LLAMA_LOG_WARN("%s: Falling back to buffered IO due to %s\n", __func__, strerror(errno));
                        auto curr_off = tell();
                        close(fd);
                        fd = -1;
                        alignment = 1;
                        init_fp("rb");
                        seek(curr_off, SEEK_SET);
                        read_raw_unsafe(ptr, len);
                        return;
                    }
                    throw std::runtime_error(format("read error: %s", strerror(errno)));
                }
                if (ret == 0) {
                    // EOF: allow if this read was only pulling alignment padding past file end
                    off_t pos = lseek(fd, 0, SEEK_CUR);
                    if (pos != -1 && (size_t) pos == size) {
                        std::memset(reinterpret_cast<char *>(ptr) + bytes_read, 0, len - bytes_read);
                        return;
                    }
                    throw std::runtime_error("unexpectedly reached end of file");
                }

                bytes_read += (size_t) ret;
            }
            if (bytes_read < len) {
                if (start_off + bytes_read == size) {
                    std::memset(reinterpret_cast<char *>(ptr) + bytes_read, 0, len - bytes_read);
                } else {
                    throw std::runtime_error("unexpectedly reached end of file");
                }
            }
        }
    }

    void read_aligned_chunk(void * dest, size_t len) {
        const size_t offset = tell();
        read_raw_at(dest, offset, len);
        seek(offset + len, SEEK_SET);
    }

    void read_raw(void * ptr, size_t len) {
        if (has_direct_io() && alignment > 1) {
            read_aligned_chunk(ptr, len);
        } else {
            read_raw_unsafe(ptr, len);
        }
    }

    direct_read_status pread_direct_aligned(void * aligned_ptr, size_t aligned_offset, size_t aligned_len, bool allow_bounce_fallback) const {
        if (aligned_len == 0) {
            return direct_read_status::ok;
        }
        if (aligned_offset >= size) {
            throw std::runtime_error("unexpectedly reached end of file");
        }
        const size_t expected_valid = std::min(aligned_len, size - aligned_offset);
        size_t bytes_read = 0;
        while (bytes_read < expected_valid) {
            const size_t to_read = std::min<size_t>(aligned_len - bytes_read, 64 * 1024 * 1024);
            const off_t pos = static_cast<off_t>(aligned_offset + bytes_read);
            const ssize_t ret = ::pread(fd, reinterpret_cast<char *>(aligned_ptr) + bytes_read, to_read, pos);
            if (ret == -1) {
                const int err = errno;
                if (err == EINTR) {
                    continue;
                }
                if (allow_bounce_fallback && bytes_read == 0 && (err == EFAULT || err == EINVAL)) {
                    return direct_read_status::fallback_bounce;
                }
                throw std::runtime_error(format("pread error: %s", std::system_category().message(err).c_str()));
            }
            if (ret == 0) {
                break;
            }
            bytes_read += static_cast<size_t>(ret);
            if (bytes_read >= expected_valid) {
                break;
            }
            if ((static_cast<size_t>(ret) & (alignment - 1)) != 0) {
                throw std::runtime_error("unexpected unaligned short read in direct I/O");
            }
        }
        if (bytes_read < expected_valid) {
            throw std::runtime_error("unexpectedly reached end of file");
        }
        if (bytes_read < aligned_len) {
            std::memset(reinterpret_cast<char *>(aligned_ptr) + bytes_read, 0, aligned_len - bytes_read);
        }
        return direct_read_status::ok;
    }

    void read_raw_at(void * ptr, size_t offset, size_t len, void * scratch = nullptr, size_t scratch_size = 0) {
        if (len == 0) {
            return;
        }
        if (offset > size || len > size - offset) {
            throw std::runtime_error("unexpectedly reached end of file");
        }
        if (fd != -1 && alignment == 1) {
            size_t bytes_read = 0;
            while (bytes_read < len) {
                const size_t to_read = std::min<size_t>(len - bytes_read, 64 * 1024 * 1024);
                const off_t pos = static_cast<off_t>(offset + bytes_read);
                const ssize_t ret = ::pread(fd, reinterpret_cast<char *>(ptr) + bytes_read, to_read, pos);
                if (ret == -1) {
                    const int err = errno;
                    if (err == EINTR) {
                        continue;
                    }
                    throw std::runtime_error(format("pread error: %s", std::system_category().message(err).c_str()));
                }
                if (ret == 0) {
                    throw std::runtime_error("unexpectedly reached end of file");
                }
                bytes_read += static_cast<size_t>(ret);
            }
            return;
        }
        if (fd != -1 && alignment > 1) {
            const size_t mask = alignment - 1;
            const bool ptr_aligned = (reinterpret_cast<uintptr_t>(ptr) & mask) == 0;
            const bool off_aligned = (offset & mask) == 0;
            const bool len_aligned = (len & mask) == 0;

            if (ptr_aligned && off_aligned && len_aligned) {
                if (pread_direct_aligned(ptr, offset, len, /*allow_bounce_fallback=*/ true) == direct_read_status::ok) {
                    return;
                }
            }

            const size_t aligned_offset = offset & ~mask;
            const size_t aligned_end = (offset + len + mask) & ~mask;
            const size_t aligned_len = aligned_end - aligned_offset;

            struct aligned_posix_deleter {
                void operator()(void * p) const { free(p); }
            };
            std::unique_ptr<void, aligned_posix_deleter> owned_bounce;
            void * bounce = nullptr;
            size_t bounce_cap = 0;

            if (scratch != nullptr && scratch != ptr && scratch_size >= 2 * alignment && (reinterpret_cast<uintptr_t>(scratch) & mask) == 0) {
                bounce = scratch;
                bounce_cap = scratch_size & ~mask;
            } else {
                bounce_cap = std::min<size_t>(aligned_len, 4 * 1024 * 1024);
                bounce_cap = std::max<size_t>(alignment, (bounce_cap + mask) & ~mask);
                if (bounce_cap < 2 * alignment && aligned_len >= 2 * alignment) {
                    bounce_cap = 2 * alignment;
                }
                void * raw = nullptr;
                const int ret = posix_memalign(&raw, alignment, bounce_cap);
                if (ret != 0) {
                    throw std::runtime_error(format("posix_memalign failed with error %d", ret));
                }
                owned_bounce.reset(raw);
                bounce = raw;
            }

            size_t copied = 0;
            while (copied < len) {
                const size_t cur_off = offset + copied;
                const size_t win_aligned = cur_off & ~mask;
                const size_t lead_pad = cur_off - win_aligned;
                const size_t max_payload = bounce_cap - lead_pad;
                const size_t payload = std::min(len - copied, max_payload);
                const size_t win_aligned_len = (lead_pad + payload + mask) & ~mask;

                pread_direct_aligned(bounce, win_aligned, win_aligned_len, /*allow_bounce_fallback=*/ false);
                std::memcpy(reinterpret_cast<uint8_t *>(ptr) + copied,
                            reinterpret_cast<const uint8_t *>(bounce) + lead_pad,
                            payload);
                copied += payload;
            }
            return;
        }
        seek(offset, SEEK_SET);
        read_raw(ptr, len);
    }

    uint32_t read_u32() {
        uint32_t ret;
        read_raw(&ret, sizeof(ret));
        return ret;
    }

    void write_raw(const void * ptr, size_t len) const {
        if (len == 0) {
            return;
        }
        errno = 0;
        size_t ret = std::fwrite(ptr, len, 1, fp);
        if (ret != 1) {
            throw std::runtime_error(format("write error: %s", strerror(errno)));
        }
    }

    void write_u32(uint32_t val) const {
        write_raw(&val, sizeof(val));
    }

    bool has_direct_io() const {
#ifdef __APPLE__
        return fd != -1;
#else
        return fd != -1 && alignment > 1;
#endif
    }

    bool supports_concurrent_read() const {
        return fd != -1;
    }

    ~impl() {
        if (fd != -1) {
            close(fd);
        } else if (owns_fp) {
            std::fclose(fp);
        }
    }
    int fd = -1;
    std::string fname;
#endif

    size_t read_alignment() const {
        return alignment;
    }

    size_t alignment = 1;

    FILE * fp{};
    size_t size{};
    bool owns_fp = true;
};

llama_file::llama_file(const char * fname, const char * mode, const bool use_direct_io) :
    pimpl(std::make_unique<impl>(fname, mode, use_direct_io)) {}

llama_file::llama_file(FILE * file) : pimpl(std::make_unique<impl>(file)) {}

llama_file::~llama_file() = default;

size_t llama_file::tell() const { return pimpl->tell(); }
size_t llama_file::size() const { return pimpl->size; }

size_t llama_file::read_alignment() const { return pimpl->read_alignment(); }
bool llama_file::has_direct_io() const { return pimpl->has_direct_io(); }
bool llama_file::supports_concurrent_read() const { return pimpl->supports_concurrent_read(); }

int llama_file::file_id() const {
#ifdef _WIN32
    return pimpl->fp ? _fileno(pimpl->fp) : -1;
#else
    if (pimpl->fd != -1) {
        return pimpl->fd;
    }
#if defined(fileno)
    return fileno(pimpl->fp);
#else
    return ::fileno(pimpl->fp);
#endif
#endif
}

void llama_file::seek(size_t offset, int whence) const { pimpl->seek(offset, whence); }
void llama_file::read_raw(void * ptr, size_t len) { pimpl->read_raw(ptr, len); }
void llama_file::read_raw_unsafe(void * ptr, size_t len) { pimpl->read_raw_unsafe(ptr, len); }
void llama_file::read_raw_at(void * ptr, size_t offset, size_t len, void * scratch, size_t scratch_size) {
    pimpl->read_raw_at(ptr, offset, len, scratch, scratch_size);
}

uint32_t llama_file::read_u32() { return pimpl->read_u32(); }

void llama_file::write_raw(const void * ptr, size_t len) const { pimpl->write_raw(ptr, len); }
void llama_file::write_u32(uint32_t val) const { pimpl->write_u32(val); }

// llama_mmap

// Waits until no advice of llama_prefetch_rows is pending (below): a mapping goes only after that.
static void llama_prefetch_drain();

#if defined(_WIN32) || defined(_POSIX_MAPPED_FILES)
static size_t llama_mmap_page_size() {
#if defined(_WIN32)
    static const size_t page = []() {
        SYSTEM_INFO system{};
        GetSystemInfo(&system);
        return size_t(system.dwPageSize);
    }();
    return page;
#else
    static const size_t page = []() {
        const long query = sysconf(_SC_PAGESIZE);
        return query > 0 ? size_t(query) : size_t(0);
    }();
    return page;
#endif
}
#endif

struct llama_mmap::impl {
    static void align_range(size_t * first, size_t * last, size_t page_size) {
        size_t offset_in_page = *first & (page_size - 1);
        size_t offset_to_page = offset_in_page == 0 ? 0 : page_size - offset_in_page;
        *first += offset_to_page;

        *last = *last & ~(page_size - 1);

        if (*last <= *first) {
            *last = *first;
        }
    }

#ifdef _POSIX_MAPPED_FILES
    std::vector<std::pair<size_t, size_t>> mapped_fragments;
    int fadvise_fd = -1;

    impl(struct llama_file * file, size_t prefetch, bool numa) {
        size = file->size();
        int fd = file->file_id();
        int flags = MAP_SHARED;
        const int protection = PROT_READ;
        if (numa) { prefetch = 0; }
#ifdef __linux__
        if (posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL)) {
            LLAMA_LOG_WARN("warning: posix_fadvise(.., POSIX_FADV_SEQUENTIAL) failed: %s\n",
                    strerror(errno));
        }
        if (prefetch) { flags |= MAP_POPULATE; }
#endif
        addr = mmap(NULL, file->size(), protection, flags, fd, 0);
        if (addr == MAP_FAILED) {
            throw std::runtime_error(format("mmap failed: %s", strerror(errno)));
        }
#ifdef __linux__
        // The fixed SSD reclaim policy drops file-cache pages together with mappings.
        fadvise_fd = dup(fd);
        if (fadvise_fd == -1) {
            LLAMA_LOG_WARN("warning: cannot retain mmap reclaim descriptor: %s\n", strerror(errno));
        }
#endif

        if (prefetch > 0) {
            if (posix_madvise(addr, std::min(file->size(), prefetch), POSIX_MADV_WILLNEED)) {
                LLAMA_LOG_WARN("warning: posix_madvise(.., POSIX_MADV_WILLNEED) failed: %s\n",
                        strerror(errno));
            }
        }
        if (numa) {
            if (posix_madvise(addr, file->size(), POSIX_MADV_RANDOM)) {
                LLAMA_LOG_WARN("warning: posix_madvise(.., POSIX_MADV_RANDOM) failed: %s\n",
                        strerror(errno));
            }
        }

        mapped_fragments.emplace_back(0, file->size());
    }

    bool advise_random_fragment(size_t first, size_t last, size_t * len_out) {
        if (len_out) {
            *len_out = 0;
        }
        if (first > last || last > size) {
            LLAMA_LOG_WARN("warning: invalid mmap random advice range [%zu, %zu) for size %zu\n",
                    first, last, size);
            return false;
        }
        if (first == last) {
            return true;
        }

        const size_t page_size = llama_mmap_page_size();
        if (page_size == 0) {
            LLAMA_LOG_WARN("warning: sysconf(_SC_PAGESIZE) failed before POSIX_MADV_RANDOM\n");
            return false;
        }
        first -= first % page_size;
        const size_t tail = last % page_size;
        if (tail != 0) {
            last += page_size - tail;
        }
        const size_t len = last - first;

        const int rc = posix_madvise((uint8_t *) addr + first, len, POSIX_MADV_RANDOM);
        if (rc != 0) {
            LLAMA_LOG_WARN("warning: posix_madvise(..., POSIX_MADV_RANDOM) failed: %s\n", strerror(rc));
            return false;
        }
        if (len_out) {
            *len_out = len;
        }
        return true;
    }

    bool dontneed_fragment(size_t first, size_t last, size_t * len_out) {
        const size_t page_size = llama_mmap_page_size();
        align_range(&first, &last, page_size);
        size_t len = last - first;
        if (len_out) {
            *len_out = len;
        }

        if (len == 0) {
            return true;
        }

        GGML_ASSERT(first % page_size == 0);
        GGML_ASSERT(last % page_size == 0);
        GGML_ASSERT(last >= first);

#if defined(__linux__)
        bool ok = true;
        if (madvise((uint8_t *) addr + first, len, MADV_DONTNEED)) {
            LLAMA_LOG_WARN("warning: madvise(..., MADV_DONTNEED) failed: %s\n", strerror(errno));
            ok = false;
        }
        if (fadvise_fd != -1) {
            const int rc = posix_fadvise(fadvise_fd, (off_t) first, (off_t) len, POSIX_FADV_DONTNEED);
            if (rc != 0) {
                LLAMA_LOG_WARN("warning: posix_fadvise(..., POSIX_FADV_DONTNEED) failed: %s\n", strerror(rc));
                ok = false;
            }
        }
        return ok;
#elif defined(__APPLE__)
        // On Darwin, madvise(MADV_DONTNEED) only deactivates file-backed pages without
        // evicting them from the unified buffer cache; below vm_page_filecache_min those
        // clean pages stay unavailable to the host ledger. msync(MS_ASYNC | MS_INVALIDATE)
        // evicts clean read-only file-backed pages immediately, matching Linux posix_fadvise.
        if (msync((uint8_t *) addr + first, len, MS_ASYNC | MS_INVALIDATE)) {
            const int err = errno;
            LLAMA_LOG_WARN("warning: msync(..., MS_ASYNC | MS_INVALIDATE) failed: %s\n", strerror(err));
            errno = err;
            return false;
        }
        return true;
#endif
        return true;
    }

    void unmap_fragment(size_t first, size_t last) {
        const size_t page_size = llama_mmap_page_size();
        align_range(&first, &last, page_size);
        size_t len = last - first;

        if (len == 0) {
            return;
        }

        GGML_ASSERT(first % page_size == 0);
        GGML_ASSERT(last % page_size == 0);
        GGML_ASSERT(last > first);

        void * next_page_start = (uint8_t *) addr + first;

        llama_prefetch_drain();
        if (munmap(next_page_start, len)) {
            LLAMA_LOG_WARN("warning: munmap failed: %s\n", strerror(errno));
        }

        std::vector<std::pair<size_t, size_t>> new_mapped_fragments;
        for (const auto & frag : mapped_fragments) {
            if (frag.first < first && frag.second > last) {
                new_mapped_fragments.emplace_back(frag.first, first);
                new_mapped_fragments.emplace_back(last, frag.second);
            } else if (frag.first < first && frag.second > first) {
                new_mapped_fragments.emplace_back(frag.first, first);
            } else if (frag.first < last && frag.second > last) {
                new_mapped_fragments.emplace_back(last, frag.second);
            } else if (frag.first >= first && frag.second <= last) {
            } else {
                new_mapped_fragments.push_back(frag);
            }
        }
        mapped_fragments = std::move(new_mapped_fragments);
    }

    ~impl() {
        llama_prefetch_drain();
        for (const auto & frag : mapped_fragments) {
            if (munmap((char *) addr + frag.first, frag.second - frag.first)) {
                LLAMA_LOG_WARN("warning: munmap failed: %s\n", strerror(errno));
            }
        }
#ifdef __linux__
        if (fadvise_fd != -1) {
            close(fadvise_fd);
        }
#endif
    }
#elif defined(_WIN32)
    HANDLE hMapping = nullptr;

    impl(struct llama_file * file, size_t prefetch, bool numa) {
        GGML_UNUSED(numa);

        size = file->size();

        HANDLE hFile = (HANDLE) _get_osfhandle(file->file_id());

        hMapping = CreateFileMappingA(hFile, NULL, PAGE_READONLY, 0, 0, NULL);

        if (hMapping == NULL) {
            DWORD error = GetLastError();
            throw std::runtime_error(format("CreateFileMappingA failed: %s", llama_format_win_err(error).c_str()));
        }

        addr = MapViewOfFile(hMapping, FILE_MAP_READ, 0, 0, 0);
        DWORD error = GetLastError();

        if (addr == NULL) {
            CloseHandle(hMapping);
            throw std::runtime_error(format("MapViewOfFile failed: %s", llama_format_win_err(error).c_str()));
        }

        if (prefetch > 0) {
#if _WIN32_WINNT >= 0x602
            BOOL (WINAPI *pPrefetchVirtualMemory) (HANDLE, ULONG_PTR, PWIN32_MEMORY_RANGE_ENTRY, ULONG);
            HMODULE hKernel32 = GetModuleHandleW(L"kernel32.dll");

            pPrefetchVirtualMemory = (decltype(pPrefetchVirtualMemory))(void *) GetProcAddress(hKernel32, "PrefetchVirtualMemory");

            if (pPrefetchVirtualMemory) {
                WIN32_MEMORY_RANGE_ENTRY range;
                range.VirtualAddress = addr;
                range.NumberOfBytes = (SIZE_T) std::min(size, prefetch);
                if (!pPrefetchVirtualMemory(GetCurrentProcess(), 1, &range, 0)) {
                    LLAMA_LOG_WARN("warning: PrefetchVirtualMemory failed: %s\n",
                            llama_format_win_err(GetLastError()).c_str());
                }
            }
#else
            LLAMA_LOG_DEBUG("skipping PrefetchVirtualMemory because _WIN32_WINNT < 0x602\n");
#endif
        }
    }

    bool dontneed_fragment(size_t first, size_t last, size_t * len_out) {
        const size_t page_size = llama_mmap_page_size();
        if (page_size == 0) {
            return false;
        }
        align_range(&first, &last, page_size);
        const size_t len = last - first;
        if (len_out) {
            *len_out = len;
        }
        if (len == 0) {
            return true;
        }
        // Unlocking pages that are not locked removes them from the working set: a read-only view's pages go to
        // the standby list, which counts as available memory, as madvise(MADV_DONTNEED) drops them on POSIX.
        if (!VirtualUnlock((uint8_t *) addr + first, len) && GetLastError() != ERROR_NOT_LOCKED) {
            LLAMA_LOG_WARN("warning: VirtualUnlock failed: %s\n", llama_format_win_err(GetLastError()).c_str());
            return false;
        }
        return true;
    }

    bool advise_random_fragment(size_t first, size_t last, size_t * len_out) {
        GGML_UNUSED(first);
        GGML_UNUSED(last);
        if (len_out) {
            *len_out = 0;
        }
        return false;
    }

    void unmap_fragment(size_t first, size_t last) {
        GGML_UNUSED(first);
        GGML_UNUSED(last);
    }

    ~impl() {
        llama_prefetch_drain();
        if (hMapping) {
            if (addr) {
                if (!UnmapViewOfFile(addr)) {
                    LLAMA_LOG_WARN("warning: UnmapViewOfFile failed: %s\n",
                            llama_format_win_err(GetLastError()).c_str());
                }
            }
            if (!CloseHandle(hMapping)) {
                LLAMA_LOG_WARN("warning: CloseHandle failed: %s\n",
                        llama_format_win_err(GetLastError()).c_str());
            }
        }
    }
#else
    impl(struct llama_file * file, size_t prefetch, bool numa) {
        GGML_UNUSED(file);
        GGML_UNUSED(prefetch);
        GGML_UNUSED(numa);

        throw std::runtime_error("mmap not supported");
    }

    bool dontneed_fragment(size_t first, size_t last, size_t * len_out) {
        GGML_UNUSED(first);
        GGML_UNUSED(last);

        if (len_out) {
            *len_out = 0;
        }
        throw std::runtime_error("mmap not supported");
        return false;
    }

    bool advise_random_fragment(size_t first, size_t last, size_t * len_out) {
        GGML_UNUSED(first);
        GGML_UNUSED(last);
        if (len_out) {
            *len_out = 0;
        }
        return false;
    }

    void unmap_fragment(size_t first, size_t last) {
        GGML_UNUSED(first);
        GGML_UNUSED(last);

        throw std::runtime_error("mmap not supported");
    }
#endif

    void * addr;
    size_t size;
};

llama_mmap::llama_mmap(struct llama_file * file, size_t prefetch, bool numa) : pimpl(std::make_unique<impl>(file, prefetch, numa)) {}
llama_mmap::~llama_mmap() = default;

size_t llama_mmap::size() const { return pimpl->size; }
void * llama_mmap::addr() const { return pimpl->addr; }

bool llama_mmap::advise_random_fragment(size_t first, size_t last, size_t * len_out) { return pimpl->advise_random_fragment(first, last, len_out); }
bool llama_mmap::dontneed_fragment(size_t first, size_t last, size_t * len_out) { return pimpl->dontneed_fragment(first, last, len_out); }
void llama_mmap::unmap_fragment(size_t first, size_t last) { pimpl->unmap_fragment(first, last); }

#if defined(_POSIX_MEMLOCK_RANGE) || defined(_WIN32)
const bool llama_mmap::SUPPORTED = true;
#else
const bool llama_mmap::SUPPORTED = false;
#endif

// llama_mlock

struct llama_mlock::impl {
#ifdef _POSIX_MEMLOCK_RANGE
    static size_t lock_granularity() {
        return (size_t) sysconf(_SC_PAGESIZE);
    }

    bool raw_lock(const void * addr, size_t size) const {
        if (!mlock(addr, size)) {
            return true;
        }

#ifdef __APPLE__
#define MLOCK_SUGGESTION \
        "Try increasing the sysctl values 'vm.user_wire_limit' and 'vm.global_user_wire_limit' and/or " \
        "decreasing 'vm.global_no_user_wire_amount'.  Also try increasing RLIMIT_MEMLOCK (ulimit -l).\n"
#else
#define MLOCK_SUGGESTION \
        "Try increasing RLIMIT_MEMLOCK ('ulimit -l' as root).\n"
#endif

        char* errmsg = std::strerror(errno);
        bool suggest = (errno == ENOMEM);
#if defined(TARGET_OS_VISION) || defined(TARGET_OS_TV) || defined(_AIX) || defined(__HAIKU__)
        // visionOS/tvOS/Haiku don't support RLIMIT_MEMLOCK
        // Skip resource limit checks on these platforms
        suggest = false;
#else
        struct rlimit lock_limit;
        if (suggest && getrlimit(RLIMIT_MEMLOCK, &lock_limit)) {
            suggest = false;
        }
        if (suggest && ((uint64_t)lock_limit.rlim_max > (uint64_t)lock_limit.rlim_cur + size)) {
            suggest = false;
        }
#endif

        LLAMA_LOG_WARN("warning: failed to mlock %zu-byte buffer (after previously locking %zu bytes): %s\n%s",
                size, this->size, errmsg, suggest ? MLOCK_SUGGESTION : "");
        return false;
    }

    static void raw_unlock(void * addr, size_t size) {
        if (munlock(addr, size)) {
            LLAMA_LOG_WARN("warning: failed to munlock buffer: %s\n", std::strerror(errno));
        }
    }
#elif defined(_WIN32)
    static size_t lock_granularity() {
        SYSTEM_INFO si;
        GetSystemInfo(&si);
        return (size_t) si.dwPageSize;
    }

    bool raw_lock(void * ptr, size_t len) const {
        for (int tries = 1; ; tries++) {
            if (VirtualLock(ptr, len)) {
                return true;
            }
            if (tries == 2) {
                LLAMA_LOG_WARN("warning: failed to VirtualLock %zu-byte buffer (after previously locking %zu bytes): %s\n",
                    len, size, llama_format_win_err(GetLastError()).c_str());
                return false;
            }

            SIZE_T min_ws_size, max_ws_size;
            if (!GetProcessWorkingSetSize(GetCurrentProcess(), &min_ws_size, &max_ws_size)) {
                LLAMA_LOG_WARN("warning: GetProcessWorkingSetSize failed: %s\n",
                        llama_format_win_err(GetLastError()).c_str());
                return false;
            }
            size_t increment = len + 1048576;
            min_ws_size += increment;
            max_ws_size += increment;
            if (!SetProcessWorkingSetSize(GetCurrentProcess(), min_ws_size, max_ws_size)) {
                LLAMA_LOG_WARN("warning: SetProcessWorkingSetSize failed: %s\n",
                        llama_format_win_err(GetLastError()).c_str());
                return false;
            }
        }
    }

    static void raw_unlock(void * ptr, size_t len) {
        if (!VirtualUnlock(ptr, len)) {
            LLAMA_LOG_WARN("warning: failed to VirtualUnlock buffer: %s\n",
                    llama_format_win_err(GetLastError()).c_str());
        }
    }
#else
    static size_t lock_granularity() {
        return (size_t) 65536;
    }

    bool raw_lock(const void * addr, size_t len) const {
        LLAMA_LOG_WARN("warning: mlock not supported on this system\n");
        return false;
    }

    static void raw_unlock(const void * addr, size_t len) {}
#endif

    impl() : addr(NULL), size(0), failed_already(false) {}

    void init(void * ptr) {
        GGML_ASSERT(addr == NULL && size == 0);
        addr = ptr;
    }

    void grow_to(size_t target_size) {
        GGML_ASSERT(addr);
        if (failed_already) {
            return;
        }
        size_t granularity = lock_granularity();
        target_size = (target_size + granularity - 1) & ~(granularity - 1);
        if (target_size > size) {
            if (raw_lock((uint8_t *) addr + size, target_size - size)) {
                size = target_size;
            } else {
                failed_already = true;
            }
        }
    }

    void * addr;
    size_t size;

    bool failed_already;
};

llama_mlock::llama_mlock() : pimpl(std::make_unique<impl>()) {}
llama_mlock::~llama_mlock() = default;

void llama_mlock::init(void * ptr) { pimpl->init(ptr); }
void llama_mlock::grow_to(size_t target_size) { pimpl->grow_to(target_size); }

#if defined(_POSIX_MEMLOCK_RANGE) || defined(_WIN32)
const bool llama_mlock::SUPPORTED = true;
#else
const bool llama_mlock::SUPPORTED = false;
#endif

size_t llama_path_max() {
    return PATH_MAX;
}

namespace {

#if defined(_WIN32) && _WIN32_WINNT >= 0x602
using llama_prefetch_fn = BOOL (WINAPI *)(HANDLE, ULONG_PTR, PWIN32_MEMORY_RANGE_ENTRY, ULONG);
llama_prefetch_fn llama_windows_prefetch() {
    static const auto prefetch = (llama_prefetch_fn)(void *) GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "PrefetchVirtualMemory");
    return prefetch;
}
#endif

// Page runs of one llama_prefetch_rows call: start address and length.
using llama_page_runs = std::vector<std::pair<uintptr_t, size_t>>;

void llama_advise_runs(const llama_page_runs & runs);

// The advice llama_prefetch_rows queues, given by one thread in the order asked. It lives as long as
// the process (never destroyed, its thread detached), so no unload waits on a thread.
struct llama_prefetch_queue {
    static constexpr size_t k_max_spare_cap = 1024;

    std::mutex mutex;
    std::condition_variable wake, idle;
    std::deque<llama_page_runs> jobs;
    llama_page_runs spare;
    bool busy = false;
    bool started = false;

    void push(llama_page_runs runs) {
        std::lock_guard<std::mutex> lock(mutex);
        jobs.push_back(std::move(runs));
        start_and_wake_locked();
    }

    void push_copy(const std::pair<uintptr_t, size_t> * data, size_t count) {
        std::lock_guard<std::mutex> lock(mutex);
        llama_page_runs runs = std::move(spare);
        spare.clear();
        runs.assign(data, data + count);
        jobs.push_back(std::move(runs));
        start_and_wake_locked();
    }

    void start_and_wake_locked() {
        if (!started) {
            started = true;
            std::thread([this] { run(); }).detach();
        }
        wake.notify_one();
    }

    // Until no advice is queued or being given.
    void drain() {
        std::unique_lock<std::mutex> lock(mutex);
        idle.wait(lock, [&] { return jobs.empty() && !busy; });
    }

    void run() {
        std::unique_lock<std::mutex> lock(mutex);
        for (;;) {
            wake.wait(lock, [&] { return !jobs.empty(); });
            llama_page_runs runs = std::move(jobs.front());
            jobs.pop_front();
            busy = true;
            lock.unlock();
            llama_advise_runs(runs);
            lock.lock();
            if (runs.capacity() <= k_max_spare_cap && runs.capacity() > spare.capacity()) {
                runs.clear();
                spare = std::move(runs);
            }
            busy = false;
            if (jobs.empty()) { idle.notify_all(); }
        }
    }
};

llama_prefetch_queue & llama_prefetch_jobs() {
    static auto * queue = new llama_prefetch_queue();
    return *queue;
}

} // namespace

static void llama_prefetch_drain() {
    llama_prefetch_jobs().drain();
}

bool llama_prefetch_rows(const void * table, size_t row_bytes, int64_t n_rows, const int32_t * rows, size_t count) {
#if defined(_WIN32) || defined(_POSIX_MAPPED_FILES)
    const size_t page = llama_mmap_page_size();
    if (page == 0) { return false; }
    if (!table || !row_bytes) { return false; }
    if (count == 0) { return true; }
    if (!rows) { return false; }
    // The pages under the rows, in order, then merged into runs of adjacent pages.
    const uintptr_t base = reinterpret_cast<uintptr_t>(table);
    const bool pow2_page = (page & (page - 1)) == 0;
    const uintptr_t page_mask = pow2_page ? ~(uintptr_t(page) - 1) : 0;
    const auto align_down = [page, pow2_page, page_mask](uintptr_t addr) -> uintptr_t {
        return pow2_page ? (addr & page_mask) : (addr - addr % page);
    };

    constexpr size_t k_stack_pages = 128;
    uintptr_t stack_pages[k_stack_pages];
    size_t n_pages = 0;
    std::vector<uintptr_t> heap_pages;
    bool use_heap = false;
    const size_t per_row_bound = 2 + row_bytes / page;
    const auto push_page = [&](uintptr_t p) {
        if (!use_heap) {
            if (n_pages < k_stack_pages) {
                stack_pages[n_pages++] = p;
                return;
            }
            const size_t min_cap = k_stack_pages * 2;
            const size_t want_cap = count <= (SIZE_MAX / per_row_bound)
                ? std::max(min_cap, count * per_row_bound)
                : min_cap;
            heap_pages.reserve(want_cap);
            heap_pages.assign(stack_pages, stack_pages + n_pages);
            use_heap = true;
        }
        heap_pages.push_back(p);
    };

    for (size_t i = 0; i < count; ++i) {
        if (rows[i] < 0 || rows[i] >= n_rows) { continue; }
        const uintptr_t first = base + size_t(rows[i]) * row_bytes;
        const uintptr_t last  = first + row_bytes - 1;
        const uintptr_t p_end = align_down(last);
        for (uintptr_t p = align_down(first); ; p += page) {
            push_page(p);
            if (p >= p_end) { break; }
        }
    }

    uintptr_t * pages_ptr = use_heap ? heap_pages.data() : stack_pages;
    if (use_heap) {
        n_pages = heap_pages.size();
    }
    if (n_pages == 0) { return true; }

    std::sort(pages_ptr, pages_ptr + n_pages);
    n_pages = size_t(std::unique(pages_ptr, pages_ptr + n_pages) - pages_ptr);

    size_t n_runs = 1;
    for (size_t i = 1; i < n_pages; ++i) {
        if (pages_ptr[i] != pages_ptr[i - 1] + page) {
            ++n_runs;
        }
    }
#if defined(__APPLE__)
    // On Darwin/XNU, each madvise(MADV_WILLNEED) call acquires vm_map locks on a single background
    // thread. During large scattered prefills (e.g. 7,000-42,000 disjoint PLE hash rows), thousands
    // of sequential madvise syscalls contend with concurrent GET_ROWS faulting threads and stall
    // subsequent decode prefetches in the queue, while the parallel worker threads already saturate
    // NVMe queue depth via concurrent faults. Keep prefetch active for small decode / speculative
    // batches and coalesced contiguous runs.
    constexpr size_t k_darwin_max_madvise_runs = 256;
    if (n_runs > k_darwin_max_madvise_runs) {
        return true;
    }
#endif
#if defined(_WIN32) && _WIN32_WINNT < 0x602
    return false;
#else
#if defined(_WIN32)
    const auto win_prefetch = llama_windows_prefetch();
    if (!win_prefetch) { return false; }
#endif
    constexpr size_t k_stack_runs = 128;
    if (n_runs <= k_stack_runs) {
        std::pair<uintptr_t, size_t> stack_runs[k_stack_runs];
        size_t r = 0;
        for (size_t i = 0; i < n_pages;) {
            size_t j = i + 1;
            while (j < n_pages && pages_ptr[j] == pages_ptr[j - 1] + page) { ++j; }
            stack_runs[r++] = { pages_ptr[i], (j - i) * page };
            i = j;
        }
#if defined(_WIN32)
        constexpr size_t k_win_inline_runs = 64;
        if (r <= k_win_inline_runs) {
            WIN32_MEMORY_RANGE_ENTRY ranges[k_win_inline_runs];
            for (size_t k = 0; k < r; ++k) {
                ranges[k] = { reinterpret_cast<void *>(stack_runs[k].first), SIZE_T(stack_runs[k].second) };
            }
            (void) win_prefetch(GetCurrentProcess(), ULONG_PTR(r), ranges, 0);
            return true;
        }
#endif
        llama_prefetch_jobs().push_copy(stack_runs, r);
    } else {
        llama_page_runs runs;
        runs.reserve(n_runs);
        for (size_t i = 0; i < n_pages;) {
            size_t j = i + 1;
            while (j < n_pages && pages_ptr[j] == pages_ptr[j - 1] + page) { ++j; }
            runs.emplace_back(pages_ptr[i], (j - i) * page);
            i = j;
        }
        llama_prefetch_jobs().push(std::move(runs));
    }
    return true;
#endif
#else
    (void) table; (void) row_bytes; (void) n_rows; (void) rows; (void) count;
    return false;
#endif
}

namespace {

void llama_advise_runs(const llama_page_runs & runs) {
#if defined(_WIN32)
#if _WIN32_WINNT >= 0x602
    const auto prefetch = llama_windows_prefetch();
    if (!prefetch) { return; }
    constexpr size_t k_stack_ranges = 64;
    WIN32_MEMORY_RANGE_ENTRY stack_ranges[k_stack_ranges];
    std::vector<WIN32_MEMORY_RANGE_ENTRY> heap_ranges;
    WIN32_MEMORY_RANGE_ENTRY * range_ptr = stack_ranges;
    if (runs.size() > k_stack_ranges) {
        heap_ranges.resize(runs.size());
        range_ptr = heap_ranges.data();
    }
    for (size_t i = 0; i < runs.size(); ++i) {
        range_ptr[i] = { reinterpret_cast<void *>(runs[i].first), SIZE_T(runs[i].second) };
    }
    (void) prefetch(GetCurrentProcess(), ULONG_PTR(runs.size()), range_ptr, 0);
#else
    (void) runs;
#endif
#elif defined(_POSIX_MAPPED_FILES)
    for (const auto & [start, bytes] : runs) {
        (void) madvise(reinterpret_cast<void *>(start), bytes, MADV_WILLNEED);
    }
#else
    (void) runs;
#endif
}

} // namespace
