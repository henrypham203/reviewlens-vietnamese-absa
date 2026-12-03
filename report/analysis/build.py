"""Regenerate the four standalone figures referenced by main.tex."""
from pathlib import Path
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager

root = Path(__file__).resolve().parent
for font in Path('/usr/share/fonts/truetype/liberation').glob('LiberationSerif*.ttf'):
    font_manager.fontManager.addfont(str(font))
plt.rcParams.update({'font.family':'Liberation Serif','font.size':11,'pdf.fonttype':42,
                     'axes.spines.top':False,'axes.spines.right':False})
def rows(name):
    with (root/'data'/name).open() as f:
        return list(csv.DictReader(f))
def save(fig,name):
    fig.savefig(root/(name+'.pdf'),bbox_inches='tight',pad_inches=.05)
    plt.close(fig)
models=rows('comparison.csv')
fig,ax=plt.subplots(figsize=(6.6,1.75))
for i,r in enumerate(models):
    d,t=[float(r[k])*100 for k in ('dev','test')]
    ax.plot([d,t],[i,i],color='#a1afba',linewidth=2)
    ax.scatter(d,i,facecolor='white',edgecolor='#17466b',label='Dev' if i==0 else None,zorder=3)
    ax.scatter(t,i,color='#17466b',label='Test' if i==0 else None,zorder=3)
ax.set(yticks=range(4),yticklabels=['TF-IDF + logistic','fastText + BiLSTM','PhoBERT (historical)','BamiBERT Specialist'],xlim=(48,68),xlabel='Joint Macro-F1 (%)',ylim=(-.5,3.5))
ax.legend(loc='lower right',frameon=False,ncol=2);save(fig,'model-comparison')
pairs=[[r for r in rows(n) if r.get('split','Test')=='Test'] for n in ('tfidf.csv','bilstm.csv','bami.csv')]
pol=['Negative','Neutral','Positive']
def heatmap(grid,labels,text,height,name):
    fig,ax=plt.subplots(figsize=(5.6,height))
    ax.imshow(grid,aspect='auto',cmap='Blues',vmin=0,vmax=100)
    ax.set(xticks=range(3),xticklabels=pol,yticks=range(len(labels)),yticklabels=labels)
    ax.xaxis.tick_top();ax.tick_params(length=0);ax.spines[:].set_visible(False)
    for (i,j),v in np.ndenumerate(grid):
        ax.text(j,i,text[i][j],ha='center',va='center',color='white' if v>60 else '#142d40')
    save(fig,name)
grid=np.array([[100*np.mean([float(x['f1']) for x in r if x['polarity']==p]) for p in pol] for r in pairs])
heatmap(grid,['TF-IDF + logistic','fastText + BiLSTM','BamiBERT Specialist'],[[f'{x:.2f}' for x in row] for row in grid],1.15,'model-polarity')
lookup={(r['aspect'],r['polarity']):r for r in pairs[-1]}
aspects=list(dict.fromkeys(r['aspect'] for r in pairs[-1]))
grid=np.array([[100*float(lookup[a,p]['f1']) for p in pol] for a in aspects])
heatmap(grid,aspects,[[f"{grid[i,j]:.1f} ({lookup[a,p]['support']})" for j,p in enumerate(pol)] for i,a in enumerate(aspects)],3.1,'aspect-polarity')
fig,ax=plt.subplots(figsize=(6.3,1.65))
for j,(split,r) in enumerate([('dev',rows('dev-pairs.csv')),('test',pairs[-1])]):
    record=json.loads((root/'data'/(split+'-metrics.json')).read_text())
    errors=list(record['aspect_errors'].values())
    fp,fn,wrong=[sum(v[key] for v in errors) for key in ('spurious','missed','sentiment')]
    tp=sum(int(v['support']) for v in r)-fn
    vals=[200*tp/(2*tp+fp+fn),200*(tp-wrong)/(2*tp+fp+fn),100*record['joint_macro_f1_30']]
    bars=ax.barh(np.arange(3)+j*.37,vals,.34,color=['#b6cbd8','#24547a'][j],label=split.title())
    ax.bar_label(bars,fmt='%.2f',padding=2,fontsize=9)
ax.set(yticks=np.arange(3)+.185,yticklabels=['Detection micro-F1','Pair micro-F1','Joint Macro-F1'],xlim=(0,102))
ax.legend(loc='upper center',bbox_to_anchor=(.5,-.15),ncol=2,frameon=False)
save(fig,'metric-comparison')
