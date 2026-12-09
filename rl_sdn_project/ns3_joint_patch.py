"""Apply the optional joint controller to an isolated author ns-3 copy only."""
from pathlib import Path
import argparse


def replace_one(text, before, after):
    if text.count(before) != 1:
        raise ValueError(f'Expected exactly one patch anchor, got {text.count(before)}: {before[:80]}')
    return text.replace(before, after)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    args = p.parse_args()
    root = args.root.resolve()
    if root.name != 'ns-3.19-joint':
        raise ValueError('Refusing to patch anything except the isolated ns-3.19-joint copy')
    h = root / 'src/point-to-point/model/switch-node.h'
    s = h.read_text()
    if 'JointPort(' in s:
        raise ValueError('Already patched; do not apply twice')
    s = replace_one(s, '#include <unordered_set>', '#include <unordered_set>\n#include <tuple>\n#include <map>')
    s = replace_one(s, '    uint32_t m_ecmpSeed;', '''    uint32_t m_ecmpSeed;
    std::map<std::tuple<uint32_t,uint32_t,uint16_t,uint16_t>,uint32_t> m_jointPorts;
    std::map<std::tuple<uint32_t,uint32_t,uint16_t,uint16_t>,uint32_t> m_jointLastSelected;''')
    s = replace_one(s, '    void SetEcmpSeed(uint32_t seed);', '''    void SetEcmpSeed(uint32_t seed);
    uint32_t JointPort(uint32_t sip, uint32_t dip, uint16_t sport, uint16_t dport);
    bool JointSetPort(uint32_t sip, uint32_t dip, uint16_t sport, uint16_t dport, uint32_t port);
    std::vector<int> JointCandidates(uint32_t dip);
    void JointRecordOutput(const CustomHeader &ch, uint32_t port);
    uint64_t m_jointPathChanges=0, m_jointFlowSelections=0;''')
    h.write_text(s)
    c = h.with_suffix('.cc')
    s = c.read_text()
    marker = '/*-----------------CONGA-----------------*/'
    s = replace_one(s, marker, '''void SwitchNode::JointRecordOutput(const CustomHeader &ch,uint32_t port) {
    if (!m_isToR || !m_isToR_hostIP.count(ch.sip) || ch.l3Prot!=0x11) return;
    auto key=std::make_tuple(ch.sip,ch.dip,ch.udp.sport,ch.udp.dport);
    auto it=m_jointLastSelected.find(key);
    if (it==m_jointLastSelected.end()) ++m_jointFlowSelections;
    else if (it->second!=port) ++m_jointPathChanges;
    m_jointLastSelected[key]=port;
}
std::vector<int> SwitchNode::JointCandidates(uint32_t dip) {
    auto entry=m_rtTable.find(dip);
    return entry==m_rtTable.end()?std::vector<int>():entry->second;
}
uint32_t SwitchNode::JointPort(uint32_t sip, uint32_t dip, uint16_t sport, uint16_t dport) {
    const auto ports = JointCandidates(dip);
    if (ports.empty()) return (uint32_t)-1;
    auto key = std::make_tuple(sip,dip,sport,dport);
    auto it = m_jointPorts.find(key);
    if (it != m_jointPorts.end() && std::find(ports.begin(),ports.end(),it->second)!=ports.end())
        return it->second;
    union { uint8_t bytes[12]; uint32_t words[3]; } buf;
    buf.words[0]=sip; buf.words[1]=dip; buf.words[2]=sport|((uint32_t)dport<<16);
    uint32_t port=ports[EcmpHash(buf.bytes,12,m_ecmpSeed)%ports.size()];
    // Cache only explicit controller overrides, so HOLD reproduces author ECMP
    // including its re-hashing when the live route set changes after failure.
    if (it!=m_jointPorts.end()) m_jointPorts.erase(it);
    return port;
}
bool SwitchNode::JointSetPort(uint32_t sip,uint32_t dip,uint16_t sport,uint16_t dport,uint32_t port) {
    auto ports = JointCandidates(dip);
    if (std::find(ports.begin(),ports.end(),port)==ports.end()) return false;
    if (port>=m_devices.size() || !m_devices[port]->IsLinkUp()) return false;
    m_jointPorts[std::make_tuple(sip,dip,sport,dport)]=port;
    return true;
}
''' + marker)
    s = replace_one(s, '    switch (Settings::lb_mode) {', '''    if (Settings::lb_mode == 11) {
        if (m_isToR && m_isToR_hostIP.count(ch.sip) && ch.l3Prot == 0x11)
            return JointPort(ch.sip,ch.dip,ch.udp.sport,ch.udp.dport);
        return DoLbFlowECMP(p,ch,nexthops);
    }
    switch (Settings::lb_mode) {''')
    s = replace_one(s, '    if (idx >= 0) {', '    if (idx >= 0) {\n        JointRecordOutput(ch,idx);')
    anchor='void SwitchNode::DoSwitchSend(Ptr<Packet> p, CustomHeader& ch, uint32_t outDev, uint32_t qIndex) {'
    s = replace_one(s, anchor, anchor+'\n    JointRecordOutput(ch,outDev);')
    c.write_text(s)
    main = root / 'scratch/network-load-balance.cc'
    s = main.read_text()
    observer = Path(__file__).with_name('ns3_joint_observer.inc').read_text()
    s = replace_one(s, 'uint32_t flow_num;', 'uint32_t flow_num;\n' + observer)
    # Jumbo experiment: retain author 1048-byte MMU cells at 1000-byte payload;
    # otherwise propagate payload + the author's conservative 48-byte framing.
    s = replace_one(s, '    Settings::packet_payload = packet_payload_size;',
        '    Settings::packet_payload = packet_payload_size;\n    SwitchMmu::MTU=packet_payload_size+48;')
    s = replace_one(s, '    QbbHelper qbb;', '''    QbbHelper qbb;
    qbb.SetDeviceAttribute("Mtu",UintegerValue(std::max(1500u,packet_payload_size+48)));''')
    s = replace_one(s, '    // rdmaHw config', '''    // Author's tabulated BDP assumes 1000-byte payload. Compute the same
    // topology-based bound before hardware setup when packetization changes.
    if (packet_payload_size!=1000) {
        CalculateRoutes(n);
        irn_bdp_lookup=0;
        for (uint32_t i=0;i<node_num;++i) {
            if (n.Get(i)->GetNodeType()!=0) continue;
            for (uint32_t j=i+1;j<node_num;++j) {
                if (n.Get(j)->GetNodeType()!=0) continue;
                uint64_t rtt=2*pairDelay[n.Get(i)][n.Get(j)]+pairTxDelay[n.Get(i)][n.Get(j)];
                uint64_t bdp=rtt*pairBw[n.Get(i)][n.Get(j)]/1000000000/8;
                irn_bdp_lookup=std::max(irn_bdp_lookup,(uint32_t)bdp);
            }
        }
        nextHop.clear();
    }
    // rdmaHw config''')
    s = replace_one(s, '        NetDeviceContainer d = qbb.Install(snode, dnode);', '''        NetDeviceContainer d = qbb.Install(snode, dnode);
        d.Get(0)->TraceConnectWithoutContext("PhyTxBegin",MakeCallback(&JointTrackPacket));
        d.Get(1)->TraceConnectWithoutContext("PhyTxBegin",MakeCallback(&JointTrackPacket));''')
    s = replace_one(s, '    Simulator::Run();', '''    const char* horizon=std::getenv("JOINT_HORIZON_NS");
    if (horizon) Simulator::Stop(NanoSeconds(std::strtoull(horizon,0,10)));
    if (lb_mode == 11) {
        const char* period=std::getenv("JOINT_PERIOD_NS");
        const char* delay=std::getenv("JOINT_DELAY_NS");
        jointPeriodNs=period?std::strtoull(period,0,10):1000000;
        jointDelayNs=delay?std::strtoull(delay,0,10):0;
        Simulator::Schedule(Seconds(flowgen_start_time)+NanoSeconds(jointPeriodNs), &JointObserve);
    }
    Simulator::Run();
    uint64_t selectedChanges=0,selectedFlows=0,remainingEcn=0,remainingOoo=0,remainingCnp=0;
    for (uint32_t i=0;i<n.GetN();++i) {
        if (n.Get(i)->GetNodeType()!=0) {
            auto sw=DynamicCast<SwitchNode>(n.Get(i));
            selectedChanges+=sw->m_jointPathChanges; selectedFlows+=sw->m_jointFlowSelections;
        } else {
            auto hw=n.Get(i)->GetObject<RdmaDriver>()->m_rdma;
            remainingEcn+=hw->cnp_by_ecn; remainingOoo+=hw->cnp_by_ooo; remainingCnp+=hw->cnp_total;
        }
    }
    std::cout << "\\nJOINT_METRICS {\\"source_tor_selected_path_changes\\":" << selectedChanges
        << ",\\"source_tor_distinct_flows\\":" << selectedFlows
        << ",\\"remaining_cnp_ecn\\":" << remainingEcn << ",\\"remaining_cnp_ooo\\":" << remainingOoo
        << ",\\"remaining_cnp_total\\":" << remainingCnp
        << ",\\"dropped_sw_ingress\\":" << Settings::dropped_pkt_sw_ingress
        << ",\\"dropped_sw_egress\\":" << Settings::dropped_pkt_sw_egress
        << ",\\"payload_size_bytes\\":" << packet_payload_size
        << ",\\"device_mtu_bytes\\":" << std::max(1500u,packet_payload_size+48)
        << ",\\"mmu_cell_bytes\\":" << SwitchMmu::MTU
        << ",\\"max_serialized_packet_bytes\\":" << jointMaxPacketBytes
        << ",\\"packet_transmit_device_events\\":" << jointPacketEvents
        << ",\\"prolet_flowlet_timeouts\\":" << ProLetRouting::nFlowletTimeout << "}" << std::endl;''')
    main.write_text(s)
    mmu_h=root/'src/point-to-point/model/switch-mmu.h'
    mmu_h.write_text(replace_one(mmu_h.read_text(),'static const unsigned MTU = 1048;', 'static unsigned MTU;'))
    mmu_c=root/'src/point-to-point/model/switch-mmu.cc'
    mmu_c.write_text(replace_one(mmu_c.read_text(),'namespace ns3 {','namespace ns3 {\nunsigned SwitchMmu::MTU=1048;'))
    print('Patched isolated copy:', root)


if __name__ == '__main__':
    main()
