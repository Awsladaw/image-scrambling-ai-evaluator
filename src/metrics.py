"""分类报告：独立于网页和训练流程。"""
import math
import torch


def classification_report(logits, targets, classes):
    logits,targets=logits.detach().float().cpu(),targets.detach().long().cpu()
    n=len(targets)
    if not n:
        raise ValueError('测试集为空')
    predictions=logits.argmax(1)
    correct=int((predictions==targets).sum())
    p,z=correct/n,1.959963984540054
    denominator=1+z*z/n
    center=(p+z*z/(2*n))/denominator
    half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/denominator
    k=len(classes)
    matrix=torch.bincount(targets*k+predictions,minlength=k*k).reshape(k,k).tolist()
    per={}
    for i,cls in enumerate(classes):
        precision=matrix[i][i]/max(1,sum(row[i] for row in matrix))
        recall=matrix[i][i]/max(1,sum(matrix[i]))
        per[cls]={'precision':precision,'recall':recall,'f1':2*precision*recall/max(1e-12,precision+recall),'support':sum(matrix[i])}
    return {'accuracy':p,'correct':correct,'total':n,'accuracy_95pct_wilson_interval':[center-half,center+half],
            'confusion_matrix':matrix,'confusion_matrix_order':classes,'per_class':per,
            **{'macro_'+key:sum(row[key] for row in per.values())/k for key in ('precision','recall','f1')}}
