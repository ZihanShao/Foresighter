"""One deterministic unpacked CPU data/target contract for both conditions."""
import torch


def model_inputs(row):
    ids = row["input_ids"]
    labels = torch.full((len(ids),), -100, dtype=torch.long)
    previous = 0
    for interval in row["supervised_token_spans"]:
        start, end = interval["start"], interval["end"]
        if not previous <= start < end <= len(ids):
            raise ValueError("Supervised intervals must be ordered, disjoint and within the sequence")
        labels[start:end] = torch.as_tensor(ids[start:end], dtype=torch.long)
        previous = end
    return ids, labels


def auxiliary_targets(input_ids,labels,span_ids,document_ids,valid):
    target=torch.full_like(labels,-100)
    if input_ids.shape[1]<3:return target
    mask=(valid[:,:-2]&valid[:,1:-1]&valid[:,2:]
        &(document_ids[:,:-2]==document_ids[:,1:-1])&(document_ids[:,1:-1]==document_ids[:,2:])
        &(labels[:,1:-1]!=-100)&(labels[:,2:]!=-100)
        &(span_ids[:,1:-1]>=0)&(span_ids[:,1:-1]==span_ids[:,2:]))
    target[:,:-2]=torch.where(mask,input_ids[:,2:],-100)
    return target


def collate_records(records,*,pad_token_id):
    if not records:raise ValueError('Empty batch')
    lengths=[len(r['input_ids'])for r in records]
    if min(lengths)<1:raise ValueError('Empty sequence')
    n=max(lengths);b=len(records)
    ids=torch.full((b,n),int(pad_token_id),dtype=torch.long)
    labels=torch.full((b,n),-100,dtype=torch.long)
    valid=torch.zeros(b,n,dtype=torch.bool)
    spans=torch.full((b,n),-1,dtype=torch.long)
    docs=torch.full((b,n),-1,dtype=torch.long)
    for i,row in enumerate(records):
        values,targets=model_inputs(row);length=len(values)
        ids[i,:length]=torch.tensor(values);labels[i,:length]=torch.as_tensor(targets)
        valid[i,:length]=True;docs[i,:length]=i
        for s,interval in enumerate(row['supervised_token_spans']):
            spans[i,interval['start']:interval['end']]=s
    aux=auxiliary_targets(ids,labels,spans,docs,valid)
    return {'input_ids':ids,'labels':labels,'attention_mask':valid,'document_ids':docs,
        'span_ids':spans,'aux_labels':aux,'lengths':lengths,
        'sample_ids':[r['sample_id']for r in records],'sample_orders':[r['sample_order']for r in records],
        'main_label_count':int((labels[:,1:]!=-100).sum()),'aux_label_count':int((aux!=-100).sum())}
