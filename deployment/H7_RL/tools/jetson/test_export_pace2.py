"""Generated protocol fixtures only; never represent robot experiments."""
import math
import struct
import tempfile
import unittest
import zlib
from pathlib import Path
from export_pace2 import HEADER, LOG, decode, assess, frames, export, LAYOUT, LENGTH_LAYOUT


def make_frame(elapsed, segment=0, seq=1, fault=0):
    p=bytearray(340)
    ns=1000000000+elapsed*1000
    done=elapsed>=30000000
    struct.pack_into('<8I4BIQ',p,0,LAYOUT,segment,elapsed,67,fault,0,0,0,
                     4 if done else (1 if elapsed<5000000 else 2 if elapsed<25000000 else 3),
                     segment//4,1,segment%4,2000,ns)
    for i in range(4):
        struct.pack_into('<Q',p,48+8*i,ns-1000000)
        struct.pack_into('<Q',p,80+8*i,ns+100+i)
        struct.pack_into('<Q',p,112+8*i,ns+200+i)
        p[148+i]=1;p[312+i]=1 if i<2 else 255
    x=max(0,min(20,elapsed/1e6-5));e=max(0,min(1,min(x,20-x)/2));w=e**3*(10-15*e+6*e*e)
    a,f0,f1=(.20,1.5,5) if segment<4 else (.20,5,1.5)
    struct.pack_into('<f',p,336,a)
    offset=a*w*math.sin(2*math.pi*(f0*x+(f1-f0)*x*x/40))
    target=[0.0]*4;target[segment%4]=offset*(1 if segment%4<2 else -1)
    for start,values in [(152,target),(168,target),(256,[.255,0,.255,0]),(272,[.255,.255]),(320,[1,0,0,0])]:
        struct.pack_into('<'+'f'*len(values),p,start,*values)
    struct.pack_into('<2fIf',p,296,20,1,2000,40)
    struct.pack_into('<I',p,316,(1<<(segment+1))-1 if done else (1<<segment)-1)
    header=HEADER.pack(b'JRL2',2,25,len(p),0,segment+1,seq,ns//1000)
    result=header+p
    return result+struct.pack('<I',zlib.crc32(result))


class ExportTest(unittest.TestCase):
    def test_complete_segment_and_fault_missing(self):
        rows=[decode(make_frame(t,seq=i+1)[32:-4],1,i+1,1000000+t)
              for i,t in enumerate(range(0,30000001,2000))]
        self.assertTrue(assess(rows)['usable_for_fit'])
        for row in rows:
            for h,v in zip(('lf','lr','rf','rr'),(1.0,-2.0,3.0,-4.0)):
                row[f'auxiliary_nm_{h}']=v;row[f'request_fw_nm_{h}']=v
        self.assertTrue(assess(rows)['usable_for_fit'])  # joint PD + recorded length correction
        for row in rows:
            row['left_length_m']=.34;row['right_length_m']=.35
        self.assertTrue(assess(rows)['usable_for_fit'])  # no control-domain upper gate in export
        exit_row={**rows[-1], 'phase':7, 'reason':5, 'flags':33, 'wheel_request_l_nm':1}
        self.assertTrue(assess(rows+[exit_row])['usable_for_fit'])
        self.assertFalse(assess(rows[:400]+rows[401:])['usable_for_fit'])
        self.assertFalse(assess(rows[:-1])['usable_for_fit'])
        rows[500]['fault']=4
        self.assertFalse(assess(rows)['usable_for_fit'])

    def test_fragment_crc_and_truncation(self):
        frame=make_frame(0)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'raw.bin'
            chunks=[frame[:9],frame[9:100],frame[100:]]
            p.write_bytes(b''.join(LOG.pack(1,len(c),0)+c for c in chunks))
            stats={'crc_errors':0,'bad_headers':0,'truncated_log':False}
            self.assertEqual(len(list(frames(p,stats))),1)
            self.assertEqual(stats['crc_errors'],0)
            bad=bytearray(frame);bad[160]^=1
            p.write_bytes(LOG.pack(1,len(bad),0)+bad+LOG.pack(1,len(frame),0)+frame+b'\x01')
            stats={'crc_errors':0,'bad_headers':0,'truncated_log':False}
            self.assertEqual(len(list(frames(p,stats))),1)
            self.assertEqual(stats['crc_errors'],1)
            self.assertTrue(stats['truncated_log'])

    def test_reverse_validation_contract(self):
        for segment in (4,7):
            rows=[decode(make_frame(t,segment=segment,seq=i+1)[32:-4],segment+1,i+1,1000000+t)
                  for i,t in enumerate(range(0,30000001,2000))]
            self.assertTrue(assess(rows)['usable_for_fit'])
            for row in rows:row['layout']=20261206
            result=assess(rows)
            self.assertFalse(result['usable_for_fit'])
            self.assertIn('legacy firmware; not the latest collection contract',result['errors'])

    def test_ready_and_legacy_decode(self):
        p=bytearray(make_frame(0)[32:-4]);p[32]=8
        struct.pack_into('<I',p,12,2|4|64|256)
        struct.pack_into('<2f',p,296,60,2)
        row=decode(p,0,1,1000000)
        self.assertEqual((row['phase'],row['kp'],row['kd']),(8,60,2))
        self.assertFalse(assess([row])['usable_for_fit'])
        for layout in (20261206,2026120602,2026120603,2026120604,LENGTH_LAYOUT):
            struct.pack_into('<I',p,0,layout)
            p[33:36]=bytes((0,0,0))
            self.assertEqual(decode(p[:336],0,1,1000000)['layout'],layout)

    def test_fit_validation_and_raw_handoff(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);raw=root/'input.bin';fw=root/'test.hex'
            raw.write_bytes(b''.join(LOG.pack(1,len(f),0)+f for f in (make_frame(0,0,1),make_frame(0,4,2))))
            fw.write_text('GENERATED TEST FIXTURE, NOT FIRMWARE',encoding='utf-8')
            result=export(raw,root/'out',fw,'GENERATED FIXTURE','GENERATED FIXTURE')
            self.assertEqual((root/'out/records.bin').read_bytes(),raw.read_bytes())
            self.assertEqual(len(list((root/'out/fit').glob('*.csv'))),1)
            self.assertEqual(len(list((root/'out/validation').glob('*.csv'))),1)
            self.assertFalse(result['fit_complete']);self.assertFalse(result['validation_complete'])
            self.assertEqual(result['collection_profile'],'high_frequency_supplement_8')
            self.assertFalse(result['complete_8_segments'])

    def test_amplitude_payload_and_no_20nm_gate(self):
        p=make_frame(0)[32:-4]
        self.assertAlmostEqual(decode(p,1,1,1000000)['amplitude_rad'],.20)
        with self.assertRaises(ValueError):decode(p[:336],1,1,1000000)
        rows=[decode(make_frame(t,seq=i+1)[32:-4],1,i+1,1000000+t)
              for i,t in enumerate(range(0,30000001,2000))]
        for r in rows:
            for h in ('lf','lr','rf','rr'):
                r['auxiliary_nm_'+h]=25.;r['request_fw_nm_'+h]=25.
        self.assertTrue(assess(rows)['usable_for_fit'])
        rows[100]['amplitude_rad']=.12
        self.assertIn('supplement amplitude contract mismatch',assess(rows)['errors'])


if __name__=='__main__':unittest.main()
