"""Add measurement-only rich telemetry to a copy of the frozen joint ns-3 build."""
import argparse
from pathlib import Path


def one(text,old,new):
    assert text.count(old)==1,(old[:80],text.count(old))
    return text.replace(old,new)


def main():
    p=argparse.ArgumentParser(); p.add_argument('root',type=Path); args=p.parse_args()
    root=args.root.resolve()
    if root.name!='ns-3.19-rich': raise ValueError('Only isolated ns-3.19-rich may be patched')
    main=root/'scratch/network-load-balance.cc'
    text=main.read_text()
    if 'ns3-rich-observation-v1' in text: raise ValueError('Already patched')
    a=text.index('// Joint policy bridge instrumentation.')
    b=text.index('/**\n * Read flow input',a)
    text=text[:a]+Path(__file__).with_name('ns3_rich_observer.inc').read_text()+'\n\n'+text[b:]
    text=one(text,'#include <iostream>','#include <iostream>\n#include <sstream>\n#include "ns3/flow-id-num-tag.h"')
    text=one(text,'    IntHop::multi = int_multi;',
             '''    const char* richProletLower=std::getenv("PROLET_TIMEOUT_LB_NS");
    if (richProletLower) {
        uint64_t lowerNs=std::strtoull(richProletLower,0,10);
        NS_ASSERT_MSG(lowerNs>0,"ProLet lower bound must be positive");
        prolet_flowletTimeoutLB=NanoSeconds(lowerNs);
    }
    IntHop::multi = int_multi;''')
    text=one(text,'        target_len = flow_input.maxPacketCount;',
             '        richFlowSources[flow_input.idx]=src;\n        target_len = flow_input.maxPacketCount;')
    text=one(text,'        clientHelper.SetAttribute("StatFlowID", IntegerValue(flow_input.idx));',
             '''        clientHelper.SetAttribute("StatFlowID", IntegerValue(flow_input.idx));
        std::cout << "RICH_FLOW_START {\\"fid\\":" << flow_input.idx
            << ",\\"time_ns\\":" << Simulator::Now().GetNanoSeconds()
            << ",\\"src\\":" << src << ",\\"dst\\":" << dst << ",\\"bytes\\":" << target_len
            << ",\\"sport\\":" << sport << ",\\"dport\\":" << dport << "}" << std::endl;''')
    text=one(text,'        // initialize\n        rdmahw->cnp_by_ecn = 0;',
             '''        auto &richCnp=richHostCnp[rdmahw->m_node->GetId()];
        richCnp.ecn+=rdmahw->cnp_by_ecn; richCnp.ooo+=rdmahw->cnp_by_ooo; richCnp.total+=rdmahw->cnp_total;
        // initialize
        rdmahw->cnp_by_ecn = 0;''')
    text=one(text,'void get_pfc(FILE *fout, Ptr<QbbNetDevice> dev, uint32_t type) {',
             '''void get_pfc(FILE *fout, Ptr<QbbNetDevice> dev, uint32_t type) {
    auto &richPfc=richPortPfc[std::make_pair(dev->GetNode()->GetId(),dev->GetIfIndex())];
    if (type) ++richPfc.pause; else ++richPfc.resume;''')
    text=one(text,'        d.Get(0)->TraceConnectWithoutContext("PhyTxBegin",MakeCallback(&JointTrackPacket));',
             '        d.Get(0)->TraceConnectWithoutContext("PhyTxBegin",MakeBoundCallback(&RichTrackPacket,snode->GetId()));')
    text=one(text,'        d.Get(1)->TraceConnectWithoutContext("PhyTxBegin",MakeCallback(&JointTrackPacket));',
             '        d.Get(1)->TraceConnectWithoutContext("PhyTxBegin",MakeBoundCallback(&RichTrackPacket,dnode->GetId()));')
    text=one(text,'    if (packet_payload_size!=1000) {',
             '    { // Rich experiments derive BDP for every physical link-rate/payload setting.')
    a=text.index('    const char* horizon=std::getenv("JOINT_HORIZON_NS");')
    b=text.index('    Simulator::Run();',a)+len('    Simulator::Run();')
    text=text[:a]+'''    const char* horizon=std::getenv("RICH_HORIZON_NS");
    if (horizon) Simulator::Stop(NanoSeconds(std::strtoull(horizon,0,10)));
    const char* period=std::getenv("RICH_PERIOD_NS");
    const char* delay=std::getenv("RICH_CONTROL_DELAY_NS");
    const char* telemetry=std::getenv("RICH_TELEMETRY_DELAY_NS");
    jointPeriodNs=period?std::strtoull(period,0,10):1000000;
    jointDelayNs=delay?std::strtoull(delay,0,10):6000000;
    richTelemetryDelayNs=telemetry?std::strtoull(telemetry,0,10):0;
    Simulator::Schedule(Seconds(flowgen_start_time)+NanoSeconds(jointPeriodNs), &RichSample);
    Simulator::Run();
    RichFinish();'''+text[b:]
    main.write_text(text)
    header=root/'src/point-to-point/model/switch-node.h'
    text=header.read_text()
    text=one(text,'    void JointRecordOutput(const CustomHeader &ch, uint32_t port);',
        '    void JointRecordOutput(const CustomHeader &ch, uint32_t port);\n    uint32_t RichLastSelectedPort(uint32_t sip,uint32_t dip,uint16_t sport,uint16_t dport);\n    uint32_t RichEffectivePort(uint32_t sip,uint32_t dip,uint16_t sport,uint16_t dport) const;')
    header.write_text(text)
    impl=header.with_suffix('.cc'); text=impl.read_text()
    text=one(text,'void SwitchNode::JointRecordOutput(const CustomHeader &ch,uint32_t port) {',
        '''uint32_t SwitchNode::RichEffectivePort(uint32_t sip,uint32_t dip,uint16_t sport,uint16_t dport) const {
    auto table=m_rtTable.find(dip);
    if (table==m_rtTable.end() || table->second.empty()) return (uint32_t)-1;
    const auto &ports=table->second;
    auto selected=m_jointPorts.find(std::make_tuple(sip,dip,sport,dport));
    if (selected!=m_jointPorts.end() && std::find(ports.begin(),ports.end(),selected->second)!=ports.end())
        return selected->second;
    union { uint8_t bytes[12]; uint32_t words[3]; } buf;
    buf.words[0]=sip; buf.words[1]=dip; buf.words[2]=sport|((uint32_t)dport<<16);
    return ports[EcmpHash(buf.bytes,12,m_ecmpSeed)%ports.size()];
}
uint32_t SwitchNode::RichLastSelectedPort(uint32_t sip,uint32_t dip,uint16_t sport,uint16_t dport) {
    auto entry=m_jointLastSelected.find(std::make_tuple(sip,dip,sport,dport));
    return entry==m_jointLastSelected.end()?(uint32_t)-1:entry->second;
}
void SwitchNode::JointRecordOutput(const CustomHeader &ch,uint32_t port) {''')
    impl.write_text(text)
    print('Patched measurement-only rich bridge:',root)


if __name__=='__main__': main()
