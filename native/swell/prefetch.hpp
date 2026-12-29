// Schedule only transfers, never expert selection. Each projection has its
// own 256-entry page. A hot read leaves that expert's page entry free.
// For expert e with consecutive cold uses at layers a,b, the only safe
// interval for the copy for b is [a+1,b]. Existing per-side ready/available
// semaphores protect both ends. No future token or router result is used.
static bool planning;
static U broken[3];
static U source_at[count][256];

// A later resident bank is silent until its first use. Borrow selected
// physical entries for early DMA; rebuild the original resident row during
// the intervening fully-resident stretch, before the bank is ever read.
// This consumes additional host bandwidth, but no extra GPU allocations.
struct Advance { U job, from, expert, physical, owner, issue; };
static std::vector<Advance> extra[count];
static U returned[count], due[count], departures[count], arrivals[count];
static U floated;
static void arrange() {
    for(auto &l:extra) l.clear();
    for(U i=0;i<count;++i) {
        returned[i]=departures[i]=arrivals[i]=0;
        due[i]=count;
    }
    floated=0;
    if(!lend_banks || !last || !draft_copy || staged.buf!=draft_pages.buf) return;
    U left[count]={};
    for(U j=0;j<count;++j)
        for(U e=0;e<256;++e) left[j]+=source_at[j][e]<count;
    // The opening job runs alongside embeddings. Only use heads that
    // are provably untouched until after all local moves are complete.
    U owners[count][184]={};
    for(U w=1;w<count;++w) {
        if(q6_layout::layers[w]-q6_layout::layers[w-1]>=3) due[w]=w;
        else if(w>1 && q6_layout::layers[w-1]-q6_layout::layers[w-2]>=3) due[w]=w-1;
        if(due[w]==count) continue;
        auto p=static_cast<const U*>(banks[w].meta.map);
        await_slots(w);
        U owner[184],physical[184];
        std::memcpy(owner,p+321,capacities[w]*sizeof(U));
        std::memcpy(physical,p+2881,capacities[w]*sizeof(U));
        for(U k=0;k<capacities[w];++k) {
            U id=owner[k], phys=physical[k];
            check(!id || id>256 || phys>=capacities[w],"cross late metadata");
            owners[w][phys]=id-1;
        }
    }
    // Equalize demand among the large continuous runs ahead of those gaps.
    U end=count;
    for(U j=1;j<count;++j) if(q6_layout::layers[j]-q6_layout::layers[j-1]>=3) {
        end=j;break;
    }
    if(end==count) return;
    // Measured copy opportunities at 2560 tokens. Assign extra traffic
    // only to windows with spare capacity. Limit the later refill too.
    U next[count]={};
    U room_left=208, start=0, demand[count]={};
    for(U i=0;i<end;++i) {
        U room=i==0 ? 218 : i==1 ? 267 :
            q6_layout::layers[i]>q6_layout::layers[i-1]+1 ? 284 : 0;
        if(room>left[i]) {
            demand[i]=std::min(room_left,room-left[i]);
            room_left-=demand[i];
        }
    }
    for(;;) {
        while(start<end && !demand[start]) ++start;
        if(start>=end) break;
        --demand[start];
        U j=count,w=count;
        for(U i=std::max(start+1,2u);i<end;++i) {
            if(q6_layout::layers[i]>q6_layout::layers[i-1]+1) continue;
            if(j==count || left[i]>left[j]) j=i;
        }
        if(j==count || !left[j]) break;
        for(U i=end;i<count;++i) {
            if(due[i]==count || extra[i].size()>=capacities[i]) continue;
            if(arrivals[due[i]]+left[due[i]]>=376) continue;
            if(w==count || arrivals[due[w]]>arrivals[due[i]]) w=i;
        }
        if(w==count) break;
        U &cur=next[j];
        while(cur<256 && source_at[j][cur]==count) ++cur;
        check(cur==256,"cross late count");
        U slot=U(extra[w].size());
        extra[w].push_back({j,source_at[j][cur],cur,slot,owners[w][slot],start});
        ++departures[start];++arrivals[due[w]];
        source_at[j][cur++]=count;
        --left[j];++floated;
    }
}

static void shuttle(H cmd, U j, U side, Range dst) {
    if(!floated) return;
    // Transfer write -> transfer read on loan issue. Reverse it for return.
    if(arrivals[j]) sync(cmd,4096,4096,2048,4096);
    for(U w=1;w<count;++w) if(!extra[w].empty()) {
        auto &b=banks[w];
        Z base=side*capacities[w]*stride;
        Copy c[184];
        if(departures[j]) {
            for(U i=1;i<count;++i) {
                U n=0;
                for(auto r:extra[w]) if(r.issue==j && r.from==i)
                    c[n++]={side*bytes+r.expert*stride,base+r.physical*stride,stride};
                if(n) call("vkCmdCopyBuffer",cmd,banks[i].source,b.slots.buf,n,c);
            }
        }
        if(j==due[w]) {
            // All page copies finish before this overwrite of the scratch.
            U n=0;
            for(auto r:extra[w])
                c[n++]={side*bytes+r.owner*stride,base+r.physical*stride,stride};
            call("vkCmdCopyBuffer",cmd,b.source,b.slots.buf,n,c);
        } else if(j<due[w]) {
            U n=0;
            for(auto r:extra[w]) if(r.job==j)
                c[n++]={base+r.physical*stride,dst.offset+r.expert*stride,stride};
            if(n) call("vkCmdCopyBuffer",cmd,b.slots.buf,dst.buffer,n,c);
        }
    }
    if(departures[j]) sync(cmd,4096,4096,4096,2048);
}

static void recover_late(bool ok) {
    if(!floated) return;
    for(U w=0;w<count;++w) if(!extra[w].empty() &&
             (!ok || returned[due[w]]!=7 || broken[0]<=w || broken[1]<=w || broken[2]<=w)) {
        auto &b=banks[w];
        for(auto r:extra[w]) for(U s=0;s<3;++s)
            std::memcpy(static_cast<char*>(b.slots.map)+(s*capacities[w]+r.physical)*stride,
                        b.host[s]+r.owner*stride,stride);
        restored[w]=0;
    }
}

static void plan() {
    for(U &x:broken) x=count;
    floated=0;
    if(!planning) return;
    bool need[count][256];
    U total=0;
    for(U i=0;i<count;++i) {
        auto &b=banks[i];
        const U *p=static_cast<const U*>(b.meta.map);
        alignas(32) U local[328];
        if(!(reinterpret_cast<uintptr_t>(p)&31)) {
            read_slots(local,p); p=local;
        }
        for(U e=0;e<256;++e) {
            need[i][e]=(b.slots.buf==staged.buf || !p[65+e]);
            total+=need[i][e];
        }
    }
    U next[256]={}, freeAt[256]={};
    U scheduled=0;
    for(U j=0;j<count;++j) {
        // An intervening fully resident layer gives the copy engine
        // room to prepare a second layer. Keep the first transfer small.
        bool gap=j && (j==1 || q6_layout::layers[j]>q6_layout::layers[j-1]+1);
        const U quota=gap ? 256 : !j ? 0 : 144;
        U used=0;
        for(U e=0;e<256;++e) {
            source_at[j][e]=count;
            while(next[e]<count && !need[next[e]][e]) ++next[e];
        }
        for(U i=j;i<count && (i==j || used<quota);++i) {
            for(U e=0;e<256;++e) if(next[e]==i && freeAt[e]<=j) {
                if(i>j && used>=quota) break;
                source_at[j][e]=i;
                freeAt[e]=i+1;
                ++next[e];
                ++used;
            }
        }
        scheduled+=used;
    }
    check(scheduled!=total,"cross-layer conservation");
    arrange();
}

static void prefetch(U j) {
    auto &b=banks[j];
    Copy runs[256];
    U group[count+1], n=0, missing=0;
    for(U i=j;i<count;++i) {
        group[i]=n;
        for(U e=0;e<256;) {
            if(source_at[j][e]!=i) { ++e; continue; }
            U first=e++;
            while(e<256 && source_at[j][e]==i) ++e;
            runs[n++]={first*stride,first*stride,(e-first)*stride};
            missing+=e-first;
        }
    }
    group[count]=n;
    for(U side=0;side<3;++side) {
        auto &job=jobs[j][side];
        Range dst=page(side);
        Copy regions[256];
        for(U k=0;k<n;++k)
            regions[k]={side*bytes+runs[k].src,dst.offset+runs[k].dst,runs[k].size};
        BeginInfo begin{{42},0,nullptr};
        check(dev.begin(job.cmd,&begin),"begin cross");
        for(U i=j;i<count;++i) if(group[i+1]>group[i])
            call("vkCmdCopyBuffer",job.cmd,banks[i].source,dst.buffer,
                 group[i+1]-group[i],regions+group[i]);
        shuttle(job.cmd,j,side,dst);
        HOT_CHECK(EndCommandBuffer,job.cmd);
        blocks[side]+=missing+departures[j]+arrivals[j];
        if(b.slots.buf!=staged.buf) {
            Z span=capacities[j]*stride;
            Range r[]={{b.source,side*bytes,bytes},{b.slots.buf,side*span,span},
                       {b.meta.buf,0,13312},dst,{tiles.buf,0,513*sizeof(U)}};
            write_set(b.load[side],5,r);
        }
    }
}
