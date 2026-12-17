"""Strict assembly of the observed MORAI VLP16 single-return UDP format.

This is specific to 75-packet, 0.2-degree MORAI frames, not a hardware driver.
Packet bytes and kernel receipt timestamps are retained without modification.
"""
from dataclasses import dataclass
import struct
from morai_common.udp_timing import kernel_metadata


@dataclass(frozen=True)
class Burst:
    packets: tuple
    sensor_tick: int


class BurstAssembler:
    def __init__(self):
        self.pending=[];self.tick=None
        self.counts=dict(complete=0,incomplete=0,invalid=0,unsynchronized=0)

    def reset(self):
        if self.pending:self.counts['incomplete']+=1
        self.pending=[];self.tick=None

    def feed(self,data,received_ns):
        if len(data)!=1206 or not isinstance(received_ns,int) or received_ns<=0:
            self.counts['invalid']+=1;self.reset();return None
        first=struct.unpack_from('<H',data,2)[0]
        if first%480 or first>=36000 or data[1204:1206]!=bytes([0x37,0x22]):
            self.counts['invalid']+=1;self.reset();return None
        for block in range(12):
            flag,angle=struct.unpack_from('<HH',data,block*100)
            if flag!=0xeeff or angle!=first+block*40:
                self.counts['invalid']+=1;self.reset();return None
        tick=struct.unpack_from('<I',data,1200)[0]
        index=first//480
        if index==0:
            self.reset();self.tick=tick
        if not self.pending and index!=0:
            self.counts['unsynchronized']+=1;return None
        if tick!=self.tick or index!=len(self.pending) or (self.pending and received_ns<self.pending[-1][1]):
            self.counts['invalid']+=1;self.reset();return None
        self.pending.append((bytes(data),received_ns))
        if len(self.pending)!=75:return None
        result=Burst(tuple(self.pending),self.tick)
        self.pending=[];self.tick=None;self.counts['complete']+=1
        return result
