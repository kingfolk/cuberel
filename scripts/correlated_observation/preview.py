#!/usr/bin/env python3
"""Static evidence preview. Host and native command-buffer axes remain separate."""
import argparse
import json
from pathlib import Path


def render(path,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    doc=json.loads(path.read_text());chosen=doc['metadata']['default_sample_id']
    sample=next(x for x in doc['samples'] if x['id']==chosen)
    spans=sample['trace']['spans'];rt=sample['runtime'];events=rt['events']
    sync=[x for x in spans if x['name']=='profile_completion_sync_ns']
    request=max(sync,key=lambda x:x['end_ns']-x['start_ns'])['request_id']
    font=FontProperties(fname='/System/Library/Fonts/STHeiti Light.ttc')
    plt.rcParams.update({'font.family':font.get_name(),'font.sans-serif':[font.get_name()],'axes.unicode_minus':False})
    fig,axes=plt.subplots(3,1,figsize=(16,11),gridspec_kw={'height_ratios':[2,4,2.3]},constrained_layout=True)
    colors={'host':'#5289d0','queue':'#dca647','gpu':'#53a89c','wait':'#b080ce','copy':'#dc7864'}
    def bar(ax,start,end,row,color,label=None):
        if end==start:ax.plot([start/1e6],[row],marker='|',markersize=10,color=color)
        else:ax.broken_barh([(start/1e6,(end-start)/1e6)],(row-.32,.64),facecolors=color,edgecolors='white',linewidth=.35)
        if label:ax.text(start/1e6+.02,row,label,va='center',fontsize=8,color='white',clip_on=True)
    ax=axes[0]
    for x in spans:
        if x['name'] in ['完整查询：准备＋执行','准备','执行']:
            row=0 if x['parent_id'] is None else 1;bar(ax,x['start_ns'],x['end_ns'],row,colors['host'],x['name'])
        elif x['name']=='请求（含排队）':bar(ax,x['start_ns'],x['end_ns'],2,colors['host'],f"request {x['id']}" if x['end_ns']-x['start_ns']>sample['wall_ns']*.035 else None)
        elif x['name']=='profile_completion_sync_ns':bar(ax,x['start_ns'],x['end_ns'],3,colors['wait'])
    ax.set(yticks=range(4),yticklabels=['完整查询','准备／执行','实际请求','主机完成同步'],xlim=(0,max(x['end_ns'] for x in spans)/1e6),ylim=(3.7,-.7),xlabel='查询单调时钟 / ms')
    ax.set_title(f"真实 warm 样本 {chosen} · wall {sample['wall_ns']/1e6:.3f} ms",loc='left',fontproperties=font,fontsize=15)
    names=['client_create_queue','metal_write_copy','client_launch_queue','metal_launch','client_sync_queue','client_sync_dispatch','client_sync_await','metal_event_wait','client_read_queue','client_read_dispatch','metal_read_copy','metal_read_pack']
    labels=['上传任务排队','主机上传复制','dispatch 任务排队','kernel 加载与编码','同步任务排队','同步 API 派发／返回','同步 future 等待','Metal event 等待','读回任务排队','读回 API 派发／返回','主机结果复制','结果包装']
    ax=axes[1];selected=[x for x in events if x['request_id']==request]
    for row,name in enumerate(names):
        for x in selected:
            if x['name']!=name:continue
            color=colors['queue'] if x['kind']=='queue' else colors['copy'] if 'copy' in name or 'pack' in name else colors['wait'] if 'wait' in name else colors['host']
            bar(ax,x['start_ns'],x['end_ns'],row,color)
    left=min(x['start_ns'] for x in selected);right=max(x['end_ns'] for x in selected)
    ax.set(yticks=range(len(names)),yticklabels=labels,xlim=(left/1e6,right/1e6),ylim=(len(names)-.3,-.7),xlabel='同一查询单调时钟 / ms（局部放大；同名区间叠绘，重叠不可相加）')
    ax.set_title(f'request {request} · 采集到的 client／server 区间（选择完成同步最久的请求）',loc='left',fontproperties=font,fontsize=12)
    ax=axes[2]
    work=[c for c in rt['commands'] if c['ops']]
    for row,c in enumerate(work):
        bar(ax,c['gpu_start_ns'],c['gpu_end_ns'],row,colors['gpu'])
        ax.text(c['gpu_end_ns']/1e6,row-.4,f"{c['ops']} dispatch · {(c['gpu_end_ns']-c['gpu_start_ns'])/1e6:.3f} ms",ha='right',fontsize=9,color='#164e45')
    signals=[c for c in rt['commands'] if not c['ops']]
    for c in signals:bar(ax,c['gpu_start_ns'],c['gpu_end_ns'],len(work),colors['queue'])
    end=max(c['gpu_end_ns'] for c in rt['commands'])
    ax.set(yticks=range(len(work)+1),yticklabels=[f"CB {c['id']}" for c in work]+['signal buffers'],xlim=(0,end/1e6),ylim=(len(work)+.7,-.7),xlabel='独立 Metal 时钟 / ms（相对首个 GPU 端点；未与上方 host 轴校准）')
    ax.set_title('真实 command-buffer GPU wall 区间；不表示逐 kernel 时间或 GPU busy',loc='left',fontproperties=font,fontsize=12)
    for ax in axes:
        ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
        for label in ax.get_yticklabels()+[ax.xaxis.label]:label.set_fontproperties(font)
    fig.savefig(out,dpi=140,facecolor='white')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('input',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if a.out.exists():p.error('output already exists')
    render(a.input,a.out)
