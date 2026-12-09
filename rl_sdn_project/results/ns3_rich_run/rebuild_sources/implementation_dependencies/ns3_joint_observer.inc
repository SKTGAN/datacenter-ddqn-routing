// Joint policy bridge instrumentation. Loaded only in isolated author copy.
// Synchronous Python inference consumes wall time, never simulated time.
uint64_t jointPeriodNs=1000000, jointDelayNs=0;
uint32_t jointPending=0;
uint32_t jointMaxPacketBytes=0;
uint64_t jointPacketEvents=0;

void JointTrackPacket(Ptr<const Packet> packet) {
    jointMaxPacketBytes=std::max(jointMaxPacketBytes,packet->GetSize());
    ++jointPacketEvents;
    NS_ASSERT_MSG(packet->GetSize()<=std::max(1500u,packet_payload_size+48),
                  "Serialized packet exceeds configured QBB device MTU");
}

Ptr<Node> JointLeaf(uint32_t host) {
    return nbr2if[n.Get(host)].begin()->first;
}

void JointApply(uint32_t fid, uint32_t expectedPort, uint32_t port) {
    jointPending=0;
    bool applied=false;
    for (uint32_t i=0;i<n.GetN();++i) {
        if (n.Get(i)->GetNodeType()!=0) continue;
        auto driver=n.Get(i)->GetObject<RdmaDriver>();
        for (auto &kv:driver->m_rdma->m_qpMap) {
            auto q=kv.second;
            if (q->m_flow_id!=fid || q->snd_una>=q->m_size) continue;
            auto source=JointLeaf(i),destination=JointLeaf(Settings::ip_to_node_id(q->dip));
            auto leaf=DynamicCast<SwitchNode>(source);
            bool physicalLive=false;
            for (auto &nb:nbr2if[source]) {
                if (nb.second.idx!=port || !nb.second.up || nb.first->GetNodeType()==0) continue;
                auto down=nbr2if[nb.first].find(destination);
                physicalLive=(down!=nbr2if[nb.first].end() && down->second.up);
            }
            if (physicalLive && leaf->JointPort(q->sip.Get(),q->dip.Get(),q->sport,q->dport)==expectedPort)
                applied=leaf->JointSetPort(q->sip.Get(),q->dip.Get(),q->sport,q->dport,port);
        }
    }
    std::cout << "JOINT_APPLY {\"time_ns\":" << Simulator::Now().GetNanoSeconds()
              << ",\"fid\":" << fid << ",\"port\":" << port
              << ",\"applied\":" << (applied?"true":"false") << "}" << std::endl;
}

void JointObserve() {
    std::cout << "JOINT_OBS {\"time_ns\":" << Simulator::Now().GetNanoSeconds()
              << ",\"pending\":" << jointPending << ",\"flows\":[";
    bool first=true;
    for (uint32_t i=0;i<n.GetN();++i) {
        if (n.Get(i)->GetNodeType()!=0) continue;
        auto driver=n.Get(i)->GetObject<RdmaDriver>();
        for (auto &kv:driver->m_rdma->m_qpMap) {
            auto q=kv.second;
            if (q->snd_una>=q->m_size) continue;
            uint32_t dst=Settings::ip_to_node_id(q->dip);
            auto source=JointLeaf(i), destination=JointLeaf(dst);
            auto leaf=DynamicCast<SwitchNode>(source);
            if (!first) std::cout << ","; first=false;
            std::cout << "{\"fid\":" << q->m_flow_id << ",\"src\":" << i
                << ",\"dst\":" << dst << ",\"src_leaf\":" << source->GetId()
                << ",\"dst_leaf\":" << destination->GetId()
                << ",\"size\":" << q->m_size << ",\"acked\":" << q->snd_una
                << ",\"sent\":" << q->snd_nxt << ",\"start_ns\":" << q->startTime.GetNanoSeconds()
                << ",\"port\":" << leaf->JointPort(q->sip.Get(),q->dip.Get(),q->sport,q->dport)
                << ",\"paths\":[";
            bool firstPath=true;
            for (int port:leaf->JointCandidates(q->dip.Get())) {
                for (auto &nb:nbr2if[source]) {
                    if ((int)nb.second.idx!=port || !nb.second.up || nb.first->GetNodeType()==0) continue;
                    auto down=nbr2if[nb.first].find(destination);
                    if (down==nbr2if[nb.first].end() || !down->second.up) continue;
                    if (!firstPath) std::cout << ","; firstPath=false;
                    std::cout << "{\"port\":" << port << ",\"spine\":" << nb.first->GetId()
                        << ",\"bps\":" << std::min(nb.second.bw,down->second.bw) << "}";
                }
            }
            std::cout << "]}";
        }
    }
    std::cout << "]}" << std::endl;
    // Reply is exactly fid expected_old_port new_port, or -1 -1 -1 for KEEP.
    long fid=-1,oldPort=-1,port=-1;
    if (!(std::cin >> fid >> oldPort >> port)) {
        std::cerr << "JOINT_ERROR controller disconnected; simulation invalid" << std::endl;
        std::exit(3);
    }
    if (fid>=0 && port>=0 && !jointPending) {
        jointPending=1;
        Simulator::Schedule(NanoSeconds(jointDelayNs),&JointApply,(uint32_t)fid,(uint32_t)oldPort,(uint32_t)port);
    }
    Simulator::Schedule(NanoSeconds(jointPeriodNs),&JointObserve);
}
