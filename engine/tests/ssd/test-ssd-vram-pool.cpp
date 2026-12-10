#include "vram-slot-table.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>

static int checks = 0;
static void require(bool ok, const char * message) {
    ++checks;
    if (!ok) throw std::runtime_error(message);
}
static void rejected(const std::function<void()> & fn) {
    bool failed = false;
    try { fn(); } catch (const std::exception &) { failed = true; }
    require(failed, "invalid pool configuration or lease operation accepted");
}
static ssd_vram_request request(int layer, int expert) {
    ssd_vram_request r = {};
    r.layer=layer;r.expert=expert;r.weight=1;
    for (int i=0;i<3;++i) r.role[i]={1,7,1000000,uint64_t(expert*3+i)*4096,4096,3,4,5,6,0};
    return r;
}
static void publish(vram_slot_table & table) {
    for (size_t i=0;i<table.admissions.size();++i) if (table.admissions[i]>=0) table.publish(i);
    table.finish();
}
// holds() against a scan of the slots: an expert is held when a slot is valid with it or reserved for its deferred
// upload (a seed's copy counts once published).
static void holds_match(const vram_slot_table & t,const char * what) {
    for (size_t layer=0;layer<t.layers.size();++layer) for (int expert=0;expert<int(t.layers[layer].held.size());++expert) {
        const bool scan=std::any_of(t.slots.begin(),t.slots.end(),[&](const vram_slot_table::entry & e){
            return (e.valid || (e.uploading && !e.seed)) && e.key.layer==int(layer) && e.key.expert==expert;});
        require(t.holds(int(layer),expert)==scan,what);
    }
}
int main() { try {
    rejected([]{vram_slot_table t(2,{1,2},true,0,true,0);});
    rejected([]{vram_slot_table t(2,{1,2},true,0,true,std::numeric_limits<double>::infinity());});
    rejected([]{vram_slot_table t(2,{1,2},false,0,true,4);});
    rejected([]{vram_slot_table t(2,{1,1},true,0,true,4);});

    auto a=request(1,0),b=request(1,1),c=request(2,2);
    ssd_vram_request pair[]={a,b};
    vram_slot_table old(2,{1,2},false),pool(2,{1,2},false,0,true);
    for (auto * t:{&old,&pool}) {
        t->next_token();t->prepare(pair,2);publish(*t);
        t->next_token();t->prepare(pair,2);
    }
    require(old.hits[0]>=0 && old.hits[1]<0,"legacy layer quota changed");
    require(pool.hits[0]>=0 && pool.hits[1]>=0,"global pool cannot use an idle layer slot");
    publish(old);publish(pool);

    // A later selected hit must be protected before an earlier miss chooses
    // a victim, including when the arena is shared with other layers.
    auto d=request(1,3);ssd_vram_request reordered[]={d,a};
    pool.next_token();pool.prepare(reordered,2);
    require(pool.hits[1]>=0 && pool.admissions[0]>=0,"selected hit was evicted by an earlier miss");
    publish(pool);

    pool.next_token();const int pinned=pool.hits[1];pool.slots[pinned].native_refs=1;
    pool.prepare(&c,1);
    require(pool.admissions[0]>=0 && pool.admissions[0]!=pinned,"cross-layer admission evicted native lease");
    publish(pool);rejected([&]{pool.clear();});
    pool.slots[pinned].native_refs=0;
    int ready[2]={};ssd_vram_request lookup[]={a,c};
    const auto generation=pool.acquire_slots(lookup,2,ready);
    require(ready[0]>=0 && ready[1]>=0,"global lookup lost a layer identity");
    rejected([&]{pool.prepare(&b,1);});pool.release_ready(generation);
    lookup[0].layer=2;lookup[1].role[0].ctime_ns++;
    const auto stale=pool.acquire_slots(lookup,2,ready);
    require(ready[0]<0 && ready[1]<0,"global lookup accepted wrong layer or stale payload");
    pool.release_ready(stale);

    // Global logical slots grow and shrink at block boundaries without
    // changing layer heat. Live leases and uploading tail entries block shrink.
    const double retained_heat=pool.layers[1].counts[0];
    pool.reserve_global(6);pool.resize_global(6);
    require(pool.slots.size()==6 && pool.layers[1].count==6 && pool.layers[2].count==6,
            "global grow did not publish every slot to every layer");
    require(pool.layers[1].counts[0]==retained_heat,"global grow reset selection heat");
    const auto resize_lease=pool.acquire_slots(&c,1,ready);
    rejected([&]{pool.resize_global(2);});pool.release_ready(resize_lease);
    pool.slots[5].uploading=true;rejected([&]{pool.resize_global(5);});pool.slots[5].uploading=false;
    pool.resize_global(2);
    require(pool.slots.size()==2 && pool.layers[1].count==2 && pool.layers[2].count==2,
            "global shrink left stale layer bounds");
    require(pool.layers[1].counts[0]==retained_heat,"global shrink reset selection heat");
    rejected([&]{old.resize_global(3);});

    vram_slot_table decay(1,{1,2},true,0,true,2);
    for(int i=0;i<4;++i){decay.next_token();decay.prepare(&a,1);publish(decay);}
    const double hot=decay.layers[1].counts[0];
    decay.next_token();decay.prepare(&c,1);
    require(decay.admissions[0]<0,"one cold observation displaced a hotter layer");
    require(decay.layers[1].counts[0]==hot,"victim scoring trained another layer");
    publish(decay);
    // The score cached while another layer was prepared must be invalidated
    // when this layer's history is brought up to date in the same token.
    decay.prepare(&a,1);
    require(decay.score(decay.slots[0])==decay.layers[1].counts[0],"cached decay applied twice in one token");
    publish(decay);
    for(int i=0;i<6;++i)decay.next_token();
    decay.prepare(&c,1);
    require(decay.admissions[0]==0,"unvisited layer did not age across tokens");publish(decay);
    decay.abort();require(!decay.slots[0].valid && decay.layers[1].counts[0]==0,"abort retained cache payload or history");

    vram_slot_table slow(1,{1},true,2.5,false,4),legacy(1,{1},true,2.5);
    for(int i=0;i<3;++i){
        for(auto * t:{&slow,&legacy}){t->next_token();t->prepare(&a,1);}
        if(i==2)require(slow.admissions[0]>=0 && legacy.admissions[0]<0,"half-life did not affect admission only");
        publish(slow);publish(legacy);
    }
    // Prefill seeds take only empty slots and never evict. Their selection count is zero, so the unused ones are
    // decode's first victims; the ones decode never selected are released before the next prompt's seeds, keeping
    // their experts for anything that does not need the slot. A seed decode selects becomes an ordinary entry.
    {
        vram_slot_table t(3,{1},true,0,true,16);
        t.next_token();
        const auto r5=request(1,5),r7=request(1,7),r8=request(1,8),r9=request(1,9);
        t.prepare(&r5,1);require(t.admissions[0]>=0,"decode did not admit into an empty slot");publish(t);
        const int s7=t.reserve_cold_prefill(r7),s8=t.reserve_cold_prefill(r8);
        require(s7>=0 && s8>=0 && t.free_slots(1)==0 && t.reserve_cold_prefill(r9)<0 && t.reserve_cold_prefill(r5)<0,
                "a seed took a slot that was not empty");
        t.publish_cold_prefill(size_t(s7),r7);t.publish_cold_prefill(size_t(s8),r8);
        require(t.slots[size_t(s7)].seed && t.layers[1].counts[7]==0 && t.layers[1].counts[8]==0,"a seed changed decode's counts");
        t.next_token();t.prepare(&r7,1);require(t.hits[0]==s7,"decode missed a published seed");publish(t);
        require(!t.slots[size_t(s7)].seed,"a seed decode selected did not become an ordinary entry");
        t.next_token();t.prepare(&r7,1);require(t.hits[0]==s7,"decode missed the former seed");publish(t);
        t.next_token();t.prepare(&r9,1);
        require(t.admissions[0]==s8,"decode did not evict the unused seed first");publish(t);
        require(!t.slots[size_t(s8)].seed,"the slot of an evicted seed is still a seed");
        t.next_token();
        const int s10=t.reserve_cold_prefill(request(1,10));
        require(s10<0,"a seed evicted a decode entry");
        vram_slot_table u(2,{1},true,0,true,16);
        const int a=u.reserve_cold_prefill(r7),b=u.reserve_cold_prefill(r8);
        u.publish_cold_prefill(size_t(a),r7);u.publish_cold_prefill(size_t(b),r8);
        u.next_token();u.prepare(&r7,1);publish(u);
        require(u.release_unused_seeds()==1 && u.slots[size_t(b)].valid && u.slots[size_t(b)].preloaded &&
                !u.slots[size_t(b)].seed && u.holds(1,8) && !u.slots[size_t(a)].preloaded && !u.slots[size_t(a)].seed,
                "the seed decode never selected was not released with its expert, or the selected one was");
        // the next prompt's seed takes the released slot as if empty; routed again, the released expert is its seed
        require(u.free_slots(1)==1,"a released seed's slot is not free for the next prompt's seeds");
        u.adopt_preloaded(&r8,1);
        require(u.slots[size_t(b)].seed && !u.slots[size_t(b)].preloaded && u.free_slots(1)==0,
                "the next prompt did not adopt the released expert it routes");
    }
    // Preloads (filled at load, no request having named their experts): held like any entry. A prefill's pass makes
    // the ones it routes in a layer seeds of its prompt (adopt_preloaded); its seeds take the others of the layers it
    // has reached as if empty, never those of a layer ahead of it. A decode miss takes one as if empty, at the price
    // of an empty slot; decode's first selection of one makes it an ordinary entry.
    {
        vram_slot_table t(4,{1,2},true,0,true,16);
        const auto p1=request(1,1),p2=request(1,2),p3=request(2,3),p4=request(2,4);
        for (const auto & r : {p1,p2,p3,p4}) {
            const int s=t.reserve_preload(r);require(s>=0,"no empty slot for a preload");t.publish_cold_prefill(size_t(s),r);
        }
        require(t.empty_slots()==0 && t.holds(1,1) && t.holds(2,4) && t.slots[0].preloaded && !t.slots[0].seed,
                "preloads are not held, preloaded entries");
        require(t.reserve_preload(request(1,5))<0,"a preload took a preloaded slot");
        holds_match(t,"held differs from the slots after preloads");
        t.adopt_preloaded(&p1,1);
        const auto valid=[](const vram_slot_table::entry & e){return e.valid;};
        const int s1=t.find(p1,valid);
        require(s1>=0 && t.slots[size_t(s1)].seed && !t.slots[size_t(s1)].preloaded,"a routed preload did not become a seed");
        require(t.free_slots(1)==1 && t.free_slots(2)==3,"the slots a seed may take do not follow the pass's layers");
        const auto r9=request(1,9);
        const int s9=t.reserve_cold_prefill(r9);
        require(s9>=0 && !t.holds(1,2) && t.holds(2,3) && t.holds(2,4) && t.reserve_cold_prefill(request(1,10))<0,
                "a seed took a slot of a layer ahead of its pass, or not the unused preload of its own");
        t.publish_cold_prefill(size_t(s9),r9);
        t.candidate_saving=t.ram_saving=100;t.drive_saving=1000;
        t.next_token();
        const auto r6=request(2,6);t.prepare(&r6,1);
        require(t.admissions[0]>=0 && t.slots[size_t(t.admissions[0])].key.expert==6 && (t.holds(2,3)!=t.holds(2,4)),
                "a decode miss did not take a preloaded slot as if empty");
        publish(t);
        const auto left=t.holds(2,3)?p3:p4;
        t.next_token();t.prepare(&left,1);
        require(t.hits[0]>=0 && !t.slots[size_t(t.hits[0])].preloaded && !t.slots[size_t(t.hits[0])].seed,
                "decode's first selection of a preload did not make it an ordinary entry");
        publish(t);
        holds_match(t,"held differs from the slots after preloads were used");
    }
    // What the tier holds, for the next-layer prefetch: admissions once published, not their victims; deferred
    // uploads from their reservation, until a block given back drops them; seeds from their publication, not while
    // copied or once cancelled, and still once released unused; a shrink of the global pool; native cancel; abort.
    {
        vram_slot_table t(3,{1,2},true,0,true,16);
        const auto r1=request(1,1),r2=request(1,2),r3=request(2,3),r4=request(2,4),r5=request(1,5);
        t.next_token();t.prepare(&r1,1);
        require(t.admissions[0]>=0 && !t.holds(1,1),"a reservation counted as held before its upload");
        holds_match(t,"held differs from the slots after a reservation");
        publish(t);require(t.holds(1,1) && !t.holds(2,1),"a published admission is not held, or under another layer");
        holds_match(t,"held differs from the slots after a publication");
        t.next_token();t.prepare(&r3,1);const int deferred=t.admissions[0];t.reserve_upload(0);t.finish();
        require(t.holds(2,3),"a deferred upload in flight is not held");holds_match(t,"held differs during a deferred upload");
        t.publish_upload(size_t(deferred),r3);require(t.holds(2,3),"a published deferred upload is not held");
        t.next_token();t.prepare(&r2,1);t.reserve_upload(0);t.finish();
        const int slot2=std::find_if(t.slots.begin(),t.slots.end(),[&](const vram_slot_table::entry & e){return e.uploading;})-t.slots.begin();
        t.cancel_upload(size_t(slot2),r2);
        require(!t.holds(1,2) && t.holds(1,1) && t.holds(2,3),"a deferred upload of a block given back is still held");
        holds_match(t,"held differs after a dropped upload");
        t.next_token();t.prepare(&r2,1);publish(t);require(t.holds(1,2),"the third admission is not held");
        // full: the next admission evicts the coldest entry, which is no longer held
        t.next_token();t.prepare(&r5,1);
        require(t.admissions[0]>=0 && !t.holds(1,5),"no eviction for a new expert in a full pool");
        holds_match(t,"held differs after an eviction");publish(t);holds_match(t,"held differs after an eviction's publication");
        require(t.holds(1,5) && int(t.holds(1,1))+int(t.holds(1,2))+int(t.holds(2,3))==2,"the admission or its victim");
        // seeds: held from their publication, a cancelled one never, an unused published one still once released
        vram_slot_table s(4,{1,2},true,0,true,16);
        const int seed1=s.reserve_cold_prefill(r1),seed4=s.reserve_cold_prefill(r4);
        require(seed1>=0 && seed4>=0 && !s.holds(1,1) && !s.holds(2,4),"a seed being copied is held before its publication");
        holds_match(s,"held differs while seeds are copied");
        s.cancel_cold_prefill(size_t(seed4),r4);require(!s.holds(2,4),"a cancelled seed is held");
        s.publish_cold_prefill(size_t(seed1),r1);require(s.holds(1,1),"a published seed is not held");
        holds_match(s,"held differs after a seed's publication");
        require(s.release_unused_seeds()==1 && s.holds(1,1),"a released seed is no longer held");
        holds_match(s,"held differs after the seeds");
        // reclaim: a shrink of the global pool drops what its tail slots held
        vram_slot_table g(2,{1,2},true,0,true,16);g.reserve_global(4);g.resize_global(4);
        const ssd_vram_request four[]={r1,r2,r5,request(1,6)};
        g.next_token();g.prepare(four,4);publish(g);
        require(g.holds(1,1) && g.holds(1,2) && g.holds(1,5) && g.holds(1,6),"four admissions are not held");
        g.resize_global(2);holds_match(g,"held differs after a shrink");
        require(int(g.holds(1,1))+int(g.holds(1,2))+int(g.holds(1,5))+int(g.holds(1,6))==2,"a shrink kept what it dropped");
        g.invalidate();holds_match(g,"held differs after a native cancel");require(!g.holds(1,1) && !g.holds(1,2),"cancelled payload held");
        t.abort();require(!t.holds(1,5) && !t.holds(2,3),"abort kept what the tier held");holds_match(t,"held differs after abort");
        require(!t.holds(0,1) && !t.holds(7,1) && !t.holds(1,-1) && !t.holds(1,999),"held answered outside the table");
    }
    // Decode's replacements, priced by what a use of an expert saves when the tier serves it: a candidate's
    // (candidate_saving), and a victim's against its RAM copy where the RAM cache keeps one (ram_saving), else against
    // the drive (drive_saving). Before the prices are measured only the fixed minimum count takes a free slot; then
    // any expert does, and a full table replaces its least used entry when count x candidate_saving exceeds that
    // entry's count x its saving. Where the tier saves a candidate nothing it admits nothing.
    {
        const auto a=request(1,1),b=request(1,2);
        const auto price=[](vram_slot_table & t,double candidate,double ram,double drive){
            t.candidate_saving=candidate;t.ram_saving=ram;t.drive_saving=drive;};
        vram_slot_table t(1,{1},true,2.5,true,16);
        t.next_token();t.prepare(&a,1);require(t.admissions[0]<0,"an unpriced table admitted below the minimum count");publish(t);
        price(t,100,100,1000);
        t.next_token();t.prepare(&a,1);require(t.admissions[0]>=0,"a priced table refused a free slot");publish(t);
        t.next_token();t.prepare(&b,1);
        require(t.admissions[0]<0,"one selection replaced an entry whose uses would come from the drive");publish(t);
        t.layers[1].counts[2]=20; // as if b had been selected in most of the recent tokens
        t.next_token();t.prepare(&b,1);
        require(t.admissions[0]>=0 && t.evictions==1,"a candidate worth more than its victim's loss was refused");publish(t);
        // a victim the RAM cache keeps a copy of costs only its uses' RAM hits (here a tenth of a drive read's): b at
        // four times a's count replaces a where the RAM cache keeps a copy of a, not where it does not
        for (const bool copy : {true,false}) {
            vram_slot_table u(1,{1},true,2.5,true,16);price(u,100,100,1000);
            if(copy)u.ram_holds=[](void *,int32_t layer,int32_t expert){return int(layer==1 && expert==1);};
            u.next_token();u.prepare(&a,1);publish(u);
            u.layers[1].counts[2]=3;
            u.next_token();u.prepare(&b,1);
            require((u.admissions[0]>=0)==copy,"a victim's RAM copy did not set what replacing it gives up");publish(u);
        }
        vram_slot_table none(1,{1},true,0,true,16);price(none,0,0,1000);
        none.next_token();none.prepare(&a,1);require(none.admissions[0]<0,"a tier that saves nothing on a candidate admitted");publish(none);
    }
    // A shrink gives up the least valuable entries (compaction): the most valuable of the leaving slots' entries move
    // into empty slots below the boundary first, then onto entries worth less; live slots neither move nor take a move.
    {
        vram_slot_table t(4,{1},true,0,true,16);
        const ssd_vram_request four[]={request(1,1),request(1,2),request(1,3),request(1,4)};
        t.next_token();t.prepare(four,4);publish(t);
        const int head_cold=t.slots[0].key.expert,head_warm=t.slots[1].key.expert;
        const int tail_hot=t.slots[2].key.expert,tail_cold=t.slots[3].key.expert;
        auto & counts=t.layers[1].counts;
        counts[size_t(head_cold)]=1;counts[size_t(head_warm)]=3;counts[size_t(tail_hot)]=5;counts[size_t(tail_cold)]=.5;
        const auto moves=t.compaction(2);
        require(moves.size()==1 && moves[0].first==2 && moves[0].second==0,
                "compaction did not put the hottest leaving entry on the coldest kept one, and stop there");
        const auto evicted=t.evictions;
        t.move_entry(2,0);t.resize_global(2);
        require(t.holds(1,tail_hot) && t.holds(1,head_warm) && !t.holds(1,head_cold) && !t.holds(1,tail_cold) &&
                t.evictions==evicted+1,"a shrink did not give up the coldest entries");
        require(t.find(request(1,tail_hot),[](const vram_slot_table::entry & e){return e.valid;})==0,
                "the moved entry is not found in its new slot");
        holds_match(t,"held differs after a compaction");
        vram_slot_table u(4,{1},true,0,true,16);
        u.next_token();u.prepare(four,4);publish(u);
        u.change(u.slots[1],[](vram_slot_table::entry & x){x={};});
        const auto into_empty=u.compaction(2);
        require(into_empty.size()==1 && into_empty[0].second==1,"a leaving entry did not take the empty slot below first");
        u.slots[2].uploading=true;u.slots[3].uploading=true;
        require(u.compaction(2).empty(),"a slot being uploaded moved");
        u.slots[2].uploading=u.slots[3].uploading=false;u.slots[1].locked=true;u.slots[0].native_refs=1;
        require(u.compaction(2).empty(),"a live slot took a move");
        u.slots[1].locked=false;u.slots[0].native_refs=0;
        rejected([&]{u.move_entry(1,0);});
    }
    // Layers whose experts differ in size: a class a size, each with its layers' share of the pool's slots, any
    // prefix of the global pool within a slot of each share and the whole pool exactly its layers' experts. A layer's
    // admissions, seeds and shrink moves stay in slots of its class.
    {
        const std::vector<uint8_t> per_layer={0,0,0,1};       // layers 1 and 2: class 0; layer 3: class 1
        const std::vector<int> pool_layers={1,2,3};
        const auto order=vram_slot_table::sequence(per_layer,pool_layers,3*8);
        size_t big=0;
        for (size_t n=1;n<=order.size();++n) {
            big+=order[n-1]==1;
            require(std::fabs(double(big)-double(n)/3)<1,"a prefix of the pool strays a slot or more from a class's share");
        }
        require(big==8,"the whole pool is not each class's layers' experts");
        vram_slot_table t(6,pool_layers,true,0,true,16,1,92,8);
        t.set_classes(per_layer);
        size_t small=0;
        for (size_t i=0;i<t.slots.size();++i) { require(t.slot_class(i)==order[i],"the table's classes are not the sequence"); small+=order[i]==0; }
        require(small==4,"six slots of three layers do not give two classes four and two");
        require(t.free_slots(1)==4 && t.free_slots(3)==2,"a layer counts free slots of another class");
        // layer 3's experts take its two slots; layer 1's fill the four small ones, then evict among them though the
        // big ones are free
        t.next_token();
        const ssd_vram_request big_two[]={request(3,1),request(3,2)};
        t.prepare(big_two,2);
        require(t.admissions[0]>=0 && t.admissions[1]>=0 && t.slot_class(size_t(t.admissions[0]))==1 &&
                t.slot_class(size_t(t.admissions[1]))==1,"a layer's expert took a slot of another size");
        publish(t);
        // free them again: the small class must not take them
        for (auto & e:t.slots) if (e.key.layer==3) t.change(e,[](vram_slot_table::entry & x){x={};});
        const ssd_vram_request small_five[]={request(1,1),request(1,2),request(1,3),request(1,4),request(1,5)};
        t.next_token();t.prepare(small_five,5);
        size_t admitted=0;
        for (int slot:t.admissions) if (slot>=0) { ++admitted; require(t.slot_class(size_t(slot))==0,"a small expert took a big slot"); }
        require(admitted==4,"the small class did not fill its own slots and stop");
        publish(t);
        require(t.free_slots(3)==2 && t.free_slots(1)==0,"the free slots of the classes are not their own");
        const int seed=t.reserve_cold_prefill(request(3,7));
        require(seed>=0 && t.slot_class(size_t(seed))==1,"a seed went into a slot of another size");
        t.cancel_cold_prefill(size_t(seed),request(3,7));
        // a shrink to the first three slots moves the leaving small entries into small slots only
        const size_t keep=3;
        for (const auto & m:t.compaction(keep)) require(t.slot_class(m.first)==t.slot_class(m.second),"a shrink moved an entry across sizes");
        size_t other=0;
        while (other<t.slots.size() && (t.slot_class(other)==1 || !t.slots[other].valid)) ++other;
        size_t empty_big=0;
        while (empty_big<t.slots.size() && (t.slot_class(empty_big)==0 || t.slots[empty_big].valid)) ++empty_big;
        require(other<t.slots.size() && empty_big<t.slots.size(),"the fixture has no small entry and no empty big slot");
        rejected([&]{t.move_entry(other,empty_big);});
        holds_match(t,"held differs in a pool of two sizes");
    }
    // Excluding GPU-homed layers from the active priority list prevents mixed slot-class starvation:
    // with 40 small trunk layers (class 0) homed and 1 larger draft layer (class 1) unheld, 100% of
    // active sequence slots belong to class 1 and logical capacity caps to 1 * experts.
    {
        std::vector<uint8_t> per_layer(41, 0);
        per_layer[40] = 1;
        const std::vector<int> active_only_draft = { 40 };
        const auto draft_seq = vram_slot_table::sequence(per_layer, active_only_draft, 8);
        require(draft_seq.size() == 8 && std::all_of(draft_seq.begin(), draft_seq.end(), [](uint8_t c) { return c == 1; }),
                "homed-layer exclusion did not assign 100% of slots to the unheld draft class");
        vram_slot_table draft_tbl(8, active_only_draft, true, 0, true, 16, 0, 92, 8);
        draft_tbl.set_classes(per_layer);
        require(draft_tbl.free_slots(40) == 8, "unheld draft layer did not receive all slots");
        rejected([&]{ draft_tbl.reserve_global(9); }); // capped at active_priority.size() * experts = 8

        // After evicting trunk layer 39 back to the sink, active pool {39, 40} splits 50%/50% (not 40:1).
        const std::vector<int> active_two = { 39, 40 };
        const auto two_seq = vram_slot_table::sequence(per_layer, active_two, 16);
        const size_t c0 = size_t(std::count(two_seq.begin(), two_seq.end(), uint8_t(0)));
        const size_t c1 = size_t(std::count(two_seq.begin(), two_seq.end(), uint8_t(1)));
        require(c0 == 8 && c1 == 8, "un-homing one trunk layer did not rebalance slot classes evenly");
    }
    // Cost-weighted victim selection & ram_copy-aware compaction:
    // A RAM-backed entry (ram_saving=127) with higher raw score (5.0 -> val=635) must be evicted
    // before a unique VRAM-only entry (drive_saving=1346) with lower raw score (1.0 -> val=1346).
    {
        vram_slot_table t(2, {1}, true, 0, true, 64, 0, 92, 32);
        t.candidate_saving = 127.0;
        t.ram_saving = 127.0;
        t.drive_saving = 1346.0;
        t.ram_holds = [](void *, int32_t layer, int32_t expert) { return int(layer == 1 && expert == 2); };
        const auto unique_e = request(1, 1), backup_e = request(1, 2), incoming = request(1, 3);
        const ssd_vram_request init[2] = { unique_e, backup_e };
        t.next_token(); t.prepare(init, 2); publish(t);
        t.layers[1].counts[1] = 1.0;  // VRAM-only: effective_value = 1346
        t.layers[1].counts[2] = 5.0;  // RAM-backed: effective_value = 635
        t.layers[1].counts[3] = 7.0;  // candidate: ~8.0 * 127 = 1016 > 635 * 1.25 = 793.75 (and < 1346)
        t.next_token(); t.prepare(&incoming, 1);
        require(t.admissions[0] >= 0 && t.has_evicted[0] == 1 && t.evicted[0].expert == 2,
                "cost-weighted victim search did not evict lower effective_value RAM-backed entry");
        publish(t);
        require(t.holds(1, 1) && !t.holds(1, 2) && t.holds(1, 3),
                "cost-weighted eviction dropped unique VRAM-only entry instead of RAM backup");

        // Zero-saving edge case: tie-break prefers evicting RAM-backed entry over VRAM-only entry.
        vram_slot_table z(2, {1}, true, 0, true, 64, 0, 92, 32);
        z.candidate_saving = 100.0; z.ram_saving = 0.0; z.drive_saving = 0.0;
        z.ram_holds = [](void *, int32_t layer, int32_t expert) { return int(layer == 1 && expert == 2); };
        z.next_token(); z.prepare(init, 2); publish(z);
        z.layers[1].counts[1] = 0.5;
        z.layers[1].counts[2] = 2.0;
        z.layers[1].counts[3] = 1.0; // after decay + 1 ~= 1.99 >= 1.5
        z.next_token(); z.prepare(&incoming, 1);
        require(z.admissions[0] >= 0 && z.has_evicted[0] && z.evicted[0].expert == 2,
                "zero-saving tie-break did not prefer evicting RAM-backed entry");
        publish(z);

        // Compaction uses the same cost-weighted effective_value & ram_copy tie-break.
        vram_slot_table cm(4, {1}, true, 0, true, 64, 0, 92, 32);
        cm.candidate_saving = 127.0; cm.ram_saving = 127.0; cm.drive_saving = 1346.0;
        cm.ram_holds = [](void *, int32_t layer, int32_t expert) { return int(layer == 1 && (expert == 0 || expert == 3)); };
        const ssd_vram_request four[4] = { request(1, 0), request(1, 1), request(1, 2), request(1, 3) };
        cm.next_token(); cm.prepare(four, 4); publish(cm);
        cm.layers[1].counts[0] = 4.0; // kept, RAM backup: val = 508
        cm.layers[1].counts[1] = 2.0; // kept, VRAM-only:  val = 2692
        cm.layers[1].counts[2] = 1.0; // tail, VRAM-only:  val = 1346 -> MUST move into slot 0!
        cm.layers[1].counts[3] = 3.0; // tail, RAM backup: val = 381  -> stays behind (dropped)
        const auto moves = cm.compaction(2);
        require(moves.size() == 1 && moves[0].first == 2 && moves[0].second == 0,
                "ram_copy-aware compaction did not rescue unique tail entry over hotter RAM-backed kept entry");

        // Zero-score compaction tie-break: unique VRAM-only tail entry replaces RAM-backed kept entry.
        for (int e = 0; e < 4; ++e) { cm.layers[1].counts[size_t(e)] = 0.0; }
        const auto tie_moves = cm.compaction(2);
        require(tie_moves.size() == 1 && tie_moves[0].first == 2 && tie_moves[0].second == 0,
                "compaction zero-score tie-break did not replace RAM-backed kept entry with unique tail entry");
    }
    // Occupied-slot admission hysteresis under priced() == true:
    // 1-hit misses still fill empty & preloaded slots immediately, but do NOT evict occupied slots
    // (even when the occupied slot has score == 0). A 2nd recent hit passes the guard and obeys 1.25x margin.
    {
        vram_slot_table t(2, {1}, true, 2.5, true, 64, 0, 92, 32);
        t.candidate_saving = 127.0; t.ram_saving = 127.0; t.drive_saving = 1346.0;
        t.ram_holds = [](void *, int32_t layer, int32_t expert) { return int(layer == 1 && expert == 1); };
        const auto e1 = request(1, 1), e2 = request(1, 2), e3 = request(1, 3), e4 = request(1, 4);
        t.next_token();
        const ssd_vram_request pair12[2] = { e1, e2 };
        t.prepare(pair12, 2);
        require(t.admissions[0] >= 0 && t.admissions[1] >= 0, "priced table rejected 1-hit fill into empty slots");
        publish(t);
        t.layers[1].counts[1] = 0.0; // occupied RAM-backed, score 0
        t.layers[1].counts[2] = 0.0; // occupied VRAM-only, score 0
        t.next_token(); t.prepare(&e3, 1);
        require(t.admissions[0] < 0, "1-hit decode miss evicted occupied RAM-backed slot");
        publish(t);
        t.next_token(); t.prepare(&e3, 1); // 2nd consecutive hit: count ~= 1.989 >= 1.5
        require(t.admissions[0] >= 0 && t.evicted[0].expert == 1,
                "2-hit decode miss failed to replace zero-score occupied RAM-backed slot");
        publish(t);
        // Only unique VRAM-only slots remain (e2 with score 0, e3 with ~1.99).
        t.layers[1].counts[4] = 0.6; // after decay + 1 ~= 1.59 (< 1.75 VRAM-only guard!)
        t.next_token(); t.prepare(&e4, 1);
        require(t.admissions[0] < 0, "below-1.75 count evicted occupied unique VRAM-only slot");
        publish(t);
        t.next_token(); t.prepare(&e4, 1); // count ~= 2.57 >= 1.75
        require(t.admissions[0] >= 0 && t.evicted[0].expert == 2,
                "hot candidate failed to evict zero-score unique VRAM-only slot");
        publish(t);
        // Profitability margin 1.10x: against RAM-backed victim at score 2.0, count 2.1 (1.05x) is rejected,
        // while count ~3.08 (> 1.5x) is admitted.
        vram_slot_table m(1, {1}, true, 2.5, true, 64, 0, 92, 32);
        m.candidate_saving = 100.0; m.ram_saving = 100.0; m.drive_saving = 1000.0;
        m.ram_holds = [](void *, int32_t, int32_t) { return 1; };
        m.next_token(); m.prepare(&e1, 1); publish(m);
        m.layers[1].counts[1] = 2.0 / std::exp2(-1.0 / 64.0); // decays to 2.0 on next token
        m.layers[1].counts[2] = 1.1 / std::exp2(-1.0 / 64.0); // becomes 2.1 (ratio 1.05 < 1.10)
        m.next_token(); m.prepare(&e2, 1);
        require(m.admissions[0] < 0, "marginal 1.05x candidate bypassed 1.10x hysteresis margin");
        publish(m);
        m.next_token(); m.prepare(&e2, 1); // count ~= 3.08 vs victim ~= 1.98 (ratio 1.55 > 1.10)
        require(m.admissions[0] >= 0, "strong 1.55x candidate was rejected by hysteresis margin");
        publish(m);
    }
    // Intra-token layer decay fairness: L0 visited at step t must NOT steal from L39 visited at step t-1
    // when both have identical routing frequency, while genuinely skipped layers (lag > 1) still decay.
    {
        vram_slot_table fair(1, {0, 39}, true, 0, true, 16, 0, 92, 32);
        fair.candidate_saving = 100.0; fair.ram_saving = 100.0; fair.drive_saving = 1000.0;
        fair.ram_holds = [](void *, int32_t, int32_t) { return 1; };
        const auto l0_e = request(0, 1), l39_e = request(39, 1);
        fair.next_token(); fair.prepare(&l39_e, 1); publish(fair); // L39.observed = 1, count = 1.0
        fair.layers[39].counts[1] = 2.0;
        fair.layers[0].observed = 1;
        fair.layers[0].counts[1] = 1.0 / std::exp2(-1.0 / 16.0);   // decays to 1.0, +1 = 2.0 at step 2
        fair.next_token(); // step = 2; L39 not visited yet in step 2 (lag = 1 -> age = 0)
        require(std::fabs(fair.score(fair.slots[0]) - 2.0) < 1e-9,
                "unvisited same-step layer L39 was prematurely decayed");
        fair.prepare(&l0_e, 1); // L0.observed = 2, count = 2.0 vs score(L39) = 2.0
        require(fair.admissions[0] < 0 && fair.slots[0].key.layer == 39,
                "L0 unfairly evicted L39 with identical frequency within the same token");
        publish(fair);
        for (int s = 0; s < 17; ++s) fair.next_token(); // step = 19, L39.observed = 1 -> lag = 18, age = 17 > 16
        require(fair.score(fair.slots[0]) < 1.0, "genuinely skipped layer did not decay across tokens");
    }
    // Fair plan_layer_seeds() early-layer allocation, bounded prefill heat, and warm topic-shift re-seeding.
    {
        std::vector<int> all_layers(40);
        for (int i = 0; i < 40; ++i) all_layers[size_t(i)] = i;
        vram_slot_table t(40 * 4, all_layers, true, 0, true, 64, 0, 92, 64);
        // Preload 4 slots per layer (experts 0..3).
        for (int l = 0; l < 40; ++l) {
            for (int e = 0; e < 4; ++e) {
                const auto rk = request(l, e);
                const int s = t.reserve_preload(rk);
                require(s >= 0, "preload failed in 40-layer fairness fixture");
                t.publish_cold_prefill(size_t(s), rk);
            }
        }
        // Prompt adopts 2 preloaded experts (0, 1) in L0, leaving 2 un-adopted L0 preloaded slots (2, 3).
        // Old formula gave floor(2 / 40) = 0 seeds to L0! New formula must give L0 all 2 of its own slots.
        std::vector<ssd_vram_request> l0_reqs;
        std::vector<int32_t> l0_routes;
        for (int e = 0; e < 10; ++e) {
            const int id = e < 2 ? e : (10 + e); // 0, 1 adopted; 12..19 non-resident
            l0_reqs.push_back(request(0, id));
            l0_routes.push_back(e < 2 ? 40 : (60 - e * 4)); // sum > 32, max >= 2
        }
        t.adopt_preloaded(l0_reqs.data(), l0_reqs.size());
        size_t own = 0, shared = 0;
        t.free_slot_counts(0, own, shared);
        require(own == 2 && shared == 0, "free_slot_counts did not isolate L0's own un-adopted preloaded slots");
        uint64_t swap_used = 0;
        const auto l0_plan = t.plan_layer_seeds(l0_reqs.data(), l0_routes.data(), l0_reqs.size(),
                40, 40, /*warm_prompt=*/false, 4096, swap_used);
        require(l0_plan.size() == 2 && !l0_plan[0].swapped && !l0_plan[1].swapped,
                "L0 was starved of its own un-adopted preloaded slots in plan_layer_seeds");
        require(l0_plan[0].has_evicted && l0_plan[1].has_evicted,
                "plan_layer_seeds did not report evicted preloaded victims for D2H demotion");
        // Verify bounded prefill heat was seeded (<= 4.0 for resident/seeded, <= 2.5 for un-seeded).
        const int seeded_e0 = l0_reqs[size_t(l0_plan[0].request_index)].expert;
        require(t.layers[0].counts[size_t(seeded_e0)] > 1.0 &&
                t.layers[0].counts[size_t(seeded_e0)] <= vram_slot_table::max_prefill_seed_heat,
                "seeded prompt expert did not receive bounded prefill heat");
        require(t.layers[0].counts[0] > 1.0 && t.layers[0].counts[0] <= vram_slot_table::max_prefill_seed_heat,
                "resident prompt expert did not receive bounded prefill heat");
        require(t.layers[0].counts[50] == 0.0, "unrouted expert received nonzero prefill heat");
        for (const auto & p : l0_plan) t.publish_cold_prefill(size_t(p.slot), l0_reqs[size_t(p.request_index)]);
        // Verify L1..L39 preloads were untouched.
        require(t.holds(1, 0) && t.holds(1, 3) && t.holds(39, 3), "L0 seeding stole a deeper layer's preload");

        // Warm-prompt topic-shift re-seeding with 0 free slots:
        // Only cold RAM-backed non-seed entries are swapped; VRAM-only entries and same-prompt seeds are untouched,
        // and the per-prompt swap byte budget caps swaps strictly.
        vram_slot_table w(4, {0, 1}, true, 0, true, 64, 0, 92, 32);
        // Experts (0, 0) and (0, 1) are RAM-backed cold decode residents; (0, 2) is unique VRAM-only; (0, 3) is hot RAM-backed.
        w.ram_holds = [](void *, int32_t layer, int32_t expert) {
            return int(layer == 0 && (expert == 0 || expert == 1 || expert == 3));
        };
        const ssd_vram_request winit[4] = { request(0, 0), request(0, 1), request(0, 2), request(0, 3) };
        w.next_token(); w.prepare(winit, 4); publish(w);
        w.layers[0].counts[0] = 0.5; // cold RAM backup -> swappable
        w.layers[0].counts[1] = 0.6; // cold RAM backup -> swappable (blocked if budget allows only 1)
        w.layers[0].counts[2] = 0.1; // very cold, BUT unique VRAM-only -> NEVER swapped
        w.layers[0].counts[3] = 8.0; // hot RAM backup (8 * 0.707 = 5.66 > 4.0 / 1.5) -> NEVER swapped
        std::vector<ssd_vram_request> topic_reqs = { request(1, 10), request(1, 11), request(1, 12) };
        std::vector<int32_t> topic_routes = { 60, 50, 40 }; // total = 150 >= 128, all rel > 1.25 -> cand_heat = 4.0
        uint64_t w_used = 0;
        const uint64_t slot_xfer = 1024;
        // Budget allows only 1 swap total (1024 bytes).
        const auto w_plan = w.plan_layer_seeds(topic_reqs.data(), topic_routes.data(), topic_reqs.size(),
                1, 2, /*warm_prompt=*/true, slot_xfer, w_used, slot_xfer);
        require(w_plan.size() == 1 && w_plan[0].swapped && w_plan[0].request_index == 0 && w_used == slot_xfer,
                "warm topic-shift re-seeding did not respect swap budget or pick hottest candidate");
        require(!w.holds(0, 0) && w.holds(0, 1) && w.holds(0, 2) && w.holds(0, 3),
                "warm topic-shift swap evicted wrong slot (expected coldest RAM backup (0,0))");
        w.publish_cold_prefill(size_t(w_plan[0].slot), topic_reqs[0]);
        // Second swap with generous budget takes (0, 1), then stops because (0, 2) is VRAM-only,
        // (0, 3) is too hot (fails 1.5x hysteresis), and (1, 10) is a seed of the current prompt.
        const auto w_plan2 = w.plan_layer_seeds(topic_reqs.data(), topic_routes.data(), topic_reqs.size(),
                1, 2, /*warm_prompt=*/false, slot_xfer, w_used, 100 * slot_xfer);
        require(w_plan2.size() == 1 && w_plan2[0].swapped && w_plan2[0].request_index == 1,
                "warm topic-shift swap violated unique VRAM-only, hysteresis, or same-prompt seed protection");
        require(!w.holds(0, 1) && w.holds(0, 2) && w.holds(0, 3) && w.holds(1, 10),
                "warm topic-shift swap touched unique VRAM-only, hot backup, or active seed");
    }
    // The request-level prior: counts as if the predicted rates had been selected, in effect at that layer's prepare.
    {
        vram_slot_table t(2,{1,2},true,0,true,16,1,2,8);
        std::vector<float> rates(8,0.0f);rates[3]=2.0f;
        t.next_token();
        rejected([&]{t.set_prior(0,rates.data(),8);}); // not a layer of the table
        rejected([&]{t.set_prior(1,rates.data(),7);}); // another expert count
        auto hot=request(1,3),cold=request(1,5);
        t.set_prior(1,rates.data(),8);
        const double memory=1/(1-std::exp2(-1.0/16));
        require(std::fabs(t.layers[1].counts[3]-2*memory)<1e-9,"the prior is not the count the rate leaves");
        ssd_vram_request both[]={cold,hot};
        t.prepare(both,2);
        require(std::fabs(t.layers[1].counts[3]-(2*memory*std::exp2(-1.0/16)+1))<1e-9,
                "the layer's prepare did not decay the prior one token and add the selection");
        require(t.admissions[0]>=0 && t.admissions[1]>=0,"free slots refused selected experts");
        publish(t);
        // in a full table the prior keeps the predicted resident against an unpredicted one's selection
        t.next_token();const auto newer=request(1,6);
        t.prepare(&newer,1);
        require(t.admissions[0]>=0 && t.slots[size_t(t.admissions[0])].key.expert==6,"the admission took no slot");
        publish(t);
        require(t.holds(1,3),"a predicted resident was evicted before an unpredicted one");
        t.next_token();t.prepare(&newer,1);
        rejected([&]{t.set_prior(1,rates.data(),8);});
        t.finish();
        vram_slot_table lru(2,{1,2},false);lru.next_token();lru.set_prior(1,nullptr,0);
        require(!lru.priors,"a table without counts took a prior");
    }
    // The lookahead: an expert of the next layer goes up ahead of its selection on prepare's terms.
    {
        vram_slot_table t(2,{1,2},true,1.5,true,16,1,2,8);
        auto a=request(2,1),b=request(2,2),c=request(2,3);
        t.next_token();
        require(t.reserve_lookahead(a,1.0)<0,"a lookahead went up before the tier knew what a use saves");
        rejected([&]{t.reserve_lookahead(a,1.5);});
        t.candidate_saving=t.ram_saving=10;t.drive_saving=100;
        static bool ram=true;
        t.ram_holds=[](void *,int32_t,int32_t){return int(ram);};
        const int slot=t.reserve_lookahead(a,0.9);
        require(slot>=0 && t.slots[size_t(slot)].uploading && !t.slots[size_t(slot)].valid,"a free slot refused the lookahead");
        require(t.holds(2,1) && t.reserve_lookahead(a,0.9)<0,"an expert on its way was admitted again");
        holds_match(t,"lookahead reservation");
        t.publish_upload(size_t(slot),a);
        require(t.layers[2].counts[1]==0,"a lookahead counted a selection decode has not made");
        t.prepare(&a,1);
        require(t.hits[0]==slot && t.lookahead_used==1 && !t.slots[size_t(slot)].lookahead,"the next layer's selection was not a hit");
        publish(t);
        // a live layer's locked slots are no victims; an idle slot is
        t.next_token();
        t.prepare(&a,1);
        const int second=t.reserve_lookahead(b,0.9);
        require(second>=0 && second!=slot,"a lookahead took the live layer's slot");
        t.finish();t.publish_upload(size_t(second),b);
        // the table is full: a first selection evicts nothing, and nothing goes for a prediction whose expert would
        // have to come back from the drive; an expert in use takes the unused lookahead's slot
        t.next_token();
        t.prepare(&a,1);publish(t);
        require(t.reserve_lookahead(c,1.0)<0,"an expert no token had selected took a slot");
        std::vector<float> rates(8,0.0f);rates[3]=0.5f;rates[1]=1.0f;
        t.next_token();t.set_prior(2,rates.data(),8);
        ram=false;
        require(t.reserve_lookahead(c,1.0)<0,"a lookahead evicted an expert only the drive has");
        ram=true;
        const int third=t.reserve_lookahead(c,1.0);
        require(third==second && t.lookahead_unused==1,"the unused lookahead was not the victim, or not counted");
        t.cancel_upload(size_t(third),c);
        holds_match(t,"lookahead cancelled");
    }
    std::printf("VRAM_GLOBAL_POOL_PASS assertions=%d\n",checks);return 0;
} catch(const std::exception & e) { std::fprintf(stderr,"VRAM_GLOBAL_POOL_FAIL: %s\n",e.what());return 1; } }
