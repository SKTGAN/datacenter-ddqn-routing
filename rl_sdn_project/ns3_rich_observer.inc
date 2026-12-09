// Measurement-only rich bridge. Sampled telemetry is delayed as an immutable
// snapshot; command pending state and execution validation use delivery time.
uint64_t jointPeriodNs=1000000, jointDelayNs=6000000, richTelemetryDelayNs=0;
uint32_t jointPending=0, jointMaxPacketBytes=0;
uint64_t jointPacketEvents=0;
uint32_t richPendingFid=0, richPendingOldPort=0, richPendingPort=0;
uint64_t richPendingSubmitNs=0;
struct RichWireStats { uint64_t bytes=0, packets=0; };
struct RichCnpStats { uint64_t ecn=0, ooo=0, total=0; };
struct RichPfcStats { uint64_t pause=0, resume=0; };
std::map<uint32_t,uint32_t> richFlowSources;
std::map<uint32_t,RichWireStats> richFlowWire;
std::map<uint32_t,RichCnpStats> richHostCnp;
std::map<std::pair<uint32_t,uint32_t>,RichPfcStats> richPortPfc;

void RichTrackPacket(uint32_t nodeId,Ptr<const Packet> packet) {
    jointMaxPacketBytes=std::max(jointMaxPacketBytes,packet->GetSize());
    ++jointPacketEvents;
    NS_ASSERT_MSG(packet->GetSize()<=std::max(1500u,packet_payload_size+48),
                  "Serialized packet exceeds configured QBB device MTU");
    FlowIDNUMTag tag;
    if (n.Get(nodeId)->GetNodeType()==0 && packet->PeekPacketTag(tag)) {
        auto source=richFlowSources.find(tag.GetId());
        if (source!=richFlowSources.end() && source->second==nodeId) {
            // Tags identify the application's original source; ACKs originate
            // at the destination and therefore are not counted as data TX.
            auto &counter=richFlowWire[tag.GetId()];
            counter.bytes+=packet->GetSize(); ++counter.packets;
        }
    }
}

Ptr<Node> JointLeaf(uint32_t host) { return nbr2if[n.Get(host)].begin()->first; }

void RichWritePort(std::ostream &out,Ptr<Node> from,Ptr<Node> to) {
    auto edge=nbr2if[from].find(to);
    NS_ASSERT_MSG(edge!=nbr2if[from].end(),"Path edge absent");
    auto info=edge->second;
    auto sw=DynamicCast<SwitchNode>(from);
    auto dev=DynamicCast<QbbNetDevice>(from->GetDevice(info.idx));
    auto pfc=richPortPfc[std::make_pair(from->GetId(),info.idx)];
    out << "{\"node\":" << from->GetId() << ",\"port\":" << info.idx
        << ",\"peer\":" << to->GetId() << ",\"bandwidth_bps\":" << info.bw
        << ",\"up\":" << (info.up?"true":"false")
        << ",\"queue_bytes\":" << dev->GetQueue()->GetNBytesTotal()
        << ",\"tx_dequeued_bytes\":" << sw->GetTxBytesOutDev(info.idx)
        << ",\"pfc_rx_pause\":" << pfc.pause << ",\"pfc_rx_resume\":" << pfc.resume << "}";
}

void RichApply(uint32_t fid,uint32_t expectedPort,uint32_t port,uint64_t submitNs) {
    jointPending=0;
    bool applied=false;
    std::string reason="flow_done";
    for (uint32_t i=0;i<n.GetN();++i) {
        if (n.Get(i)->GetNodeType()!=0) continue;
        auto driver=n.Get(i)->GetObject<RdmaDriver>();
        for (auto &kv:driver->m_rdma->m_qpMap) {
            auto q=kv.second;
            if (q->m_flow_id!=fid || q->snd_una>=q->m_size) continue;
            auto source=JointLeaf(i),destination=JointLeaf(Settings::ip_to_node_id(q->dip));
            auto leaf=DynamicCast<SwitchNode>(source);
            auto available=leaf->JointCandidates(q->dip.Get());
            if (available.empty()) { reason="no_route"; continue; }
            uint32_t current=leaf->JointPort(q->sip.Get(),q->dip.Get(),q->sport,q->dport);
            if (current!=expectedPort) { reason="old_route_changed"; continue; }
            bool found=false,live=false;
            for (auto &nb:nbr2if[source]) {
                if (nb.second.idx!=port || nb.first->GetNodeType()==0) continue;
                found=true;
                auto down=nbr2if[nb.first].find(destination);
                live=nb.second.up && down!=nbr2if[nb.first].end() && down->second.up;
            }
            if (!found) { reason="no_route"; continue; }
            if (!live) { reason="path_down"; continue; }
            if (std::find(available.begin(),available.end(),port)==available.end()) { reason="no_route"; continue; }
            applied=leaf->JointSetPort(q->sip.Get(),q->dip.Get(),q->sport,q->dport,port);
            reason=applied?"applied":"path_down";
        }
    }
    std::cout << "JOINT_APPLY {\"time_ns\":" << Simulator::Now().GetNanoSeconds()
        << ",\"submit_time_ns\":" << submitNs << ",\"fid\":" << fid
        << ",\"expected_port\":" << expectedPort << ",\"port\":" << port
        << ",\"applied\":" << (applied?"true":"false") << ",\"reason\":\"" << reason << "\"}" << std::endl;
}

void RichDeliver(uint64_t sampleNs,std::string body) {
    std::cout << "JOINT_OBS {\"schema\":\"ns3-rich-observation-v1\",\"time_ns\":" << Simulator::Now().GetNanoSeconds()
        << ",\"sample_time_ns\":" << sampleNs << ",\"pending\":" << jointPending
        << ",\"pending_scope\":\"delivery_time_command_state\"," << body << "}" << std::endl;
    long fid=-1,oldPort=-1,port=-1;
    if (!(std::cin >> fid >> oldPort >> port)) {
        std::cerr << "JOINT_ERROR rich controller disconnected; simulation invalid" << std::endl;
        std::exit(3);
    }
    if (fid>=0 && port>=0 && !jointPending) {
        jointPending=1; richPendingFid=fid; richPendingOldPort=oldPort; richPendingPort=port;
        richPendingSubmitNs=Simulator::Now().GetNanoSeconds();
        Simulator::Schedule(NanoSeconds(jointDelayNs),&RichApply,(uint32_t)fid,(uint32_t)oldPort,
                            (uint32_t)port,richPendingSubmitNs);
    }
}

void RichSample() {
    uint64_t sampleNs=Simulator::Now().GetNanoSeconds();
    std::ostringstream out;
    out.precision(17);
    out << "\"flows\":[";
    bool first=true;
    for (uint32_t i=0;i<n.GetN();++i) {
        if (n.Get(i)->GetNodeType()!=0) continue;
        auto driver=n.Get(i)->GetObject<RdmaDriver>();
        for (auto &kv:driver->m_rdma->m_qpMap) {
            auto q=kv.second;
            if (q->snd_una>=q->m_size) continue;
            uint32_t dst=Settings::ip_to_node_id(q->dip);
            auto source=JointLeaf(i),destination=JointLeaf(dst);
            auto leaf=DynamicCast<SwitchNode>(source);
            uint32_t last=leaf->RichLastSelectedPort(q->sip.Get(),q->dip.Get(),q->sport,q->dport);
            uint32_t configured=leaf->RichEffectivePort(q->sip.Get(),q->dip.Get(),q->sport,q->dport);
            uint32_t shown=(lb_mode==10 && last!=(uint32_t)-1)?last:configured;
            auto wire=richFlowWire[q->m_flow_id];
            if (!first) out << ","; first=false;
            out << "{\"fid\":" << q->m_flow_id << ",\"src\":" << i << ",\"dst\":" << dst
                << ",\"src_leaf\":" << source->GetId() << ",\"dst_leaf\":" << destination->GetId()
                << ",\"size\":" << q->m_size << ",\"acked\":" << q->snd_una
                << ",\"sent\":" << q->snd_nxt << ",\"next_seq\":" << q->snd_nxt
                << ",\"payload_generated_bytes\":" << q->stat.txTotalBytes
                << ",\"payload_generated_packets\":" << q->stat.txTotalPkts
                << ",\"tx_wire_bytes\":" << wire.bytes << ",\"tx_wire_packets\":" << wire.packets
                << ",\"qp_rate_bps\":" << q->m_rate.GetBitRate()
                << ",\"dcqcn_target_rate_bps\":" << q->mlx.m_targetRate.GetBitRate()
                << ",\"dcqcn_alpha\":" << q->mlx.m_alpha
                << ",\"start_ns\":" << q->startTime.GetNanoSeconds()
                << ",\"port\":" << shown << ",\"last_data_port\":" << last
                << ",\"port_semantics\":\"" << (lb_mode==10?"last_selected_data_port":"configured_data_port")
                << "\",\"paths\":[";
            bool firstPath=true;
            for (int port:leaf->JointCandidates(q->dip.Get())) {
                for (auto &nb:nbr2if[source]) {
                    if ((int)nb.second.idx!=port || !nb.second.up || nb.first->GetNodeType()==0) continue;
                    auto down=nbr2if[nb.first].find(destination);
                    if (down==nbr2if[nb.first].end() || !down->second.up) continue;
                    if (!firstPath) out << ","; firstPath=false;
                    out << "{\"port\":" << port << ",\"spine\":" << nb.first->GetId()
                        << ",\"bps\":" << std::min(nb.second.bw,down->second.bw) << ",\"upstream\":";
                    RichWritePort(out,source,nb.first); out << ",\"downstream\":";
                    RichWritePort(out,nb.first,destination); out << "}";
                }
            }
            out << "]}";
        }
    }
    out << "],\"host_cnp\":[";
    first=true;
    for (uint32_t i=0;i<n.GetN();++i) {
        if (n.Get(i)->GetNodeType()!=0) continue;
        auto hw=n.Get(i)->GetObject<RdmaDriver>()->m_rdma;
        auto total=richHostCnp[i];
        if (!first) out << ","; first=false;
        out << "{\"host\":" << i << ",\"scope\":\"host_receiver\",\"ecn_cumulative\":" << total.ecn+hw->cnp_by_ecn
            << ",\"ooo_cumulative\":" << total.ooo+hw->cnp_by_ooo << ",\"total_cumulative\":" << total.total+hw->cnp_total << "}";
    }
    out << "]";
    Simulator::Schedule(NanoSeconds(richTelemetryDelayNs),&RichDeliver,sampleNs,out.str());
    Simulator::Schedule(NanoSeconds(jointPeriodNs),&RichSample);
}

void RichFinish() {
    if (!jointPending) return;
    std::cout << "JOINT_APPLY {\"time_ns\":" << Simulator::Now().GetNanoSeconds()
        << ",\"submit_time_ns\":" << richPendingSubmitNs << ",\"fid\":" << richPendingFid
        << ",\"expected_port\":" << richPendingOldPort << ",\"port\":" << richPendingPort
        << ",\"applied\":false,\"reason\":\"simulation_stopped\"}" << std::endl;
    jointPending=0;
}
