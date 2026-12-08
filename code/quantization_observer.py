"""Lossless numerical records for every quantizer search candidate."""
import torch
ACTIVE=None

def set_active(observer):
 global ACTIVE
 ACTIVE=observer

class QuantizationObserver:
 def __init__(self,archive,chunk_rows=256):self.archive=archive;self.chunk_rows=chunk_rows;self.pending=[];self.current=None;self.part=0;self.total=0
 def record(self,name,search,index,zp,minimum,maximum,error):
  key=(name,search)
  if self.current is not None and key!=self.current:self.flush()
  self.current=key;self.pending.append((index,zp,minimum.detach().reshape(-1),maximum.detach().reshape(-1),error.detach().reshape(-1)))
  if len(self.pending)>=self.chunk_rows:self.flush()
 def flush(self):
  if not self.pending:return
  name,search=self.current;rows=self.pending
  self.archive.save_tensor(f'quantizer_search/candidates_{self.part:06d}.pt',{'quantizer':name,'search':search,'range_index':torch.tensor([r[0] for r in rows]),'zero_point_candidate':torch.tensor([r[1] for r in rows]),'minimum':torch.stack([r[2] for r in rows]).cpu(),'maximum':torch.stack([r[3] for r in rows]).cpu(),'error_per_channel':torch.stack([r[4] for r in rows]).cpu()})
  self.archive.emit('quantizer_search_chunks',{'part':self.part,'quantizer':name,'search':search,'candidates':len(rows),'start_range_index':rows[0][0],'end_range_index':rows[-1][0]})
  self.total+=len(rows);self.part+=1;self.pending=[]

def observe(quantizer,search,index,zp,minimum,maximum,error):
 if ACTIVE is not None:ACTIVE.record(getattr(quantizer,'audit_name','unbound'),search,index,zp,minimum,maximum,error)
