from audit import *
from docx import Document
from docx.shared import Pt,Cm
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from copy import deepcopy
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei'],'font.size':10,'axes.unicode_minus':False})
root=P.parents[1]/'报告';out=root/'ABCDF五域回放_程序重建.docx'
template=P.parents[2]/'本地归档'/'ABCDEF持续遗忘报告.docx'
doc=Document(template if template.exists() else root/'ABCDF五域经验回放训练报告.docx')
body=doc._element.body
for node in list(body):
 if node.tag!=qn('w:sectPr'):body.remove(node)
for key,rel in list(doc.part.rels.items()):
 if rel.reltype in [RT.IMAGE,RT.HYPERLINK]:doc.part.drop_rel(key)
doc.core_properties.title='持续学习——五域经验回放实验';doc.core_properties.author='';doc.core_properties.last_modified_by=''

def para(txt,size=12,head=0,bold=False,indent=True,keep=False,center=False,page=False,space=4,line=None):
    p=doc.add_paragraph(style=f'Heading {head}' if head else 'Normal');r=p.add_run(txt);r.font.size=Pt(size);r.bold=bold or bool(head)
    fmt=p.paragraph_format;fmt.space_after=Pt(space);fmt.space_before=Pt(5 if head or keep else 0);fmt.line_spacing=Pt(line or (size+7 if size>=12 else size+5));fmt.first_line_indent=Pt(24 if indent and not head else 0);fmt.keep_with_next=keep or bool(head);fmt.page_break_before=page
    el=OxmlElement('w:snapToGrid');el.set(qn('w:val'),'0');p._p.get_or_add_pPr().append(el)
    if center:p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    return p

def head(s,page=True):return para(s,20,2,page=page,space=9,line=31)
def sub(s,page=False):return para(s,12,keep=True,indent=False,bold=True,page=page,space=5)
def note(s):return para(s,10,indent=False,line=15,space=6)
def tab(header,data,widths=None,size=9,high=(),line=14):
    n=len(header);widths=widths or [1]*n
    t=doc.add_table(rows=0,cols=n);t.style='Table Grid';t.autofit=False
    wc=[Cm(14.58*z/sum(widths)) for z in widths]
    for col,w in zip(t.columns,wc):col.width=w
    for i,rr in enumerate([header]+data):
        assert len(rr)==n
        row=t.add_row();pr=row._tr.get_or_add_trPr();pr.append(OxmlElement('w:cantSplit'))
        if not i:pr.append(OxmlElement('w:tblHeader'))
        for j,(c,s) in enumerate(zip(row.cells,rr)):
            c.width=wc[j];c.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER;p=c.paragraphs[0];p.alignment=WD_ALIGN_PARAGRAPH.CENTER if len(str(s))<=28 else WD_ALIGN_PARAGRAPH.LEFT
            x=p.paragraph_format;x.space_before=x.space_after=Pt(2);x.line_spacing=Pt(line);x.keep_with_next=i==0
            e=OxmlElement('w:snapToGrid');e.set(qn('w:val'),'0');p._p.get_or_add_pPr().append(e)
            r=p.add_run(str(s));r.bold=not i or i in high;r.font.size=Pt(size);r.font.name='Times New Roman';r._element.rPr.rFonts.set(qn('w:eastAsia'),'宋体')
    return t

def fig(fig,idx,title):
    path=P/f'图{idx}.png';fig.tight_layout(pad=.6);fig.savefig(path,bbox_inches='tight',dpi=200);plt.close(fig)
    p=doc.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.paragraph_format.space_before=Pt(5);p.paragraph_format.keep_with_next=True;p.add_run().add_picture(str(path),width=Cm(14.45));para(f'图 {idx}. {title}',10,indent=False,center=True)

def mean(a):return float(np.mean(list(a)))
def ms(a):a=list(a);return f'{mean(a):.2f}±{st.stdev(a):.2f}'
def fm(x):return f'{x:.2f}'
choice=read(P/'run/frozen.json');fix=choice['fixed'];dy=choice['dynamic'];methods=['r0',fix,dy,'equal'];qa=read(P/'audit.json')
names={'r0':'无回放','equal':'等量均匀',**{m:'固定'+m[1:] for m in fixed[1:]},'up16':'正向 16','up32':'正向 32','down16':'反向 16','down32':'反向 32'}
logs=rows(P/'训练日志.csv');summary=rows(P/'逐种子结果.csv');audit=read(P/'split_audit.json');groups=['工况留出','同主题跨来源'];O='ABCDF';R='FDCBA'
mat={(o,j,s):read(P/f/f'{j}_{s}/test.json') for o,f in zip(orders,['run','reverse']) for j in range(2) for s in seeds}

def vals(m,key,j=None,o=O,split='test'):
 return [float(r[key]) for r in summary if r['order']==o and r['method']==m and r['split']==split and (j is None or r['protocol']==G[j])]
def avg(*args):return mean(vals(*args))
def diff(m,m2,key,j=None,o=O):return np.array(vals(m,key,j,o))-vals(m2,key,j,o)
def cell(m,j,t,k,key='macro_f1',o=O):return [mat[o,j,s][m][t][k][key]*(1 if key=='loss' else 100) for s in seeds]
def matrix(m,j,key='macro_f1',o=O):
 dat=[[t+' 后']+[ms(cell(m,j,t,k,key,o)) for k in o] for t in o]
 tab(['阶段']+[k+' · '+n for k,n in zip(o,['CWRU','JNU','UESTC','Ottawa','SEU'])],dat,[.65]+[1]*5,9,line=13)
def records(m,j,k,o=O):return sorted([r for r in logs if r['method']==m and r['protocol']==G[j] and r['stage']==k and r['order']==o],key=lambda r:r['seed'])
def ratios(m,j,k,o=O):return [int(rows(P/r['step_log'])[0]['old']) for r in records(m,j,k,o)]
def counts(j,k):return [sum(audit[G[j]][k]['counts'][s].values()) for s in ['train','validation','test']]
def concise(m,j,o=O):return [names[m]]+[ms(vals(m,k,j,o)) for k in ['final','learned','old','af','bwt']]
def comp(j,o=O):tab(['方案','末端均值','学完均值','旧域末端','AF','BWT'],[concise(m,j,o) for m in methods],[.9,1,1,1,1,1],8.8,high=(3,))
def chart(j):
    fig0,ax=plt.subplots(1,2,figsize=(7.5,2.9));colors=['#788691','#2d62a0','#b54421','#15806b']
    for m,c in zip(methods,colors):
        old=[];new=[]
        for i,t in enumerate(O[1:],1):
            old.append(mean(mean(cell(m,j,t,k)) for k in O[:i]));new.append(mean(cell(m,j,t,t)))
        for a,v in zip(ax,[old,new]):a.plot(range(4),v,'o-',ms=4,lw=1.5,color=c,label=names[m])
    for a,t in zip(ax,['已学旧域的平均 Macro-F1','当前域刚学完的 Macro-F1']):
        a.set_xticks(range(4),['B 后','C 后','D 后','F 后']);a.set_ylim(0,105);a.set_title(t,fontsize=10);a.grid(axis='y',alpha=.2);a.spines[['top','right']].set_visible(False)
    ax[0].legend(fontsize=7,ncol=2,loc='lower left',framealpha=.9);fig(fig0,j+1,groups[j]+'下各阶段的旧域保持及新域学习情况。')

def direction(d):return ('提高' if d>=0 else '降低')+fm(abs(d))+' 分'
para('持续学习——五域经验回放实验',24,1,space=13,line=37)
sub('摘要')
para('本实验在原六数据集遗忘探索的基础上，选取 CWRU、JNU、UESTC、Ottawa 和 SEU，仍采用 WDCNN 模型，分别按工况留出和同主题跨来源两种方式进行训练。对比每次只训练新域、按固定数量回放旧样本和随新旧域差异改变回放量三种情况，观察旧域遗忘能改善多少，同时记录新域当时能学到什么水平。')
para(f'按 A→B→C→D→F 的顺序训练，在工况留出下，无回放时学完 F 后五域平均 Macro-F1 为 {avg("r0","final",0):.2f}，采用动态回放后为 {avg(dy,"final",0):.2f}。同主题下分别为 {avg("r0","final",1):.2f} 和 {avg(dy,"final",1):.2f}。两组旧域的平均遗忘由 {avg("r0","af"):.2f} 降至 {avg(dy,"af"):.2f} 个百分点。')
para(f'验证集筛出的固定方案为每 64 个新窗口配 {fix[1:]} 个旧窗口，动态方案为{names[dy]}。两组测试结果取平均，动态方案的末端分数比该固定方案{direction(avg(dy,"final")-avg(fix,"final"))}。保持旧样本抽取总数相同，动态分配比均匀分配{direction(avg(dy,"final")-avg("equal","final"))}。反序时，同等回放总量下，差异大时多回放的一组反而较好。')
head('实验目的',False)
para('前期实验中，模型在一个工况下已经能较好地区分故障，换一个数据源训练后，原有工况下的识别率随即下降。本次实验主要解决两个问题。')
para('（1）把旧数据存储量限制在 256 个窗口，每训练 64 个新窗口，应当回放多少？增加回放量后，新域的识别率是否随之下降？',indent=False)
para('（2）当新旧域的信号相差较大时，应该多回放还是少回放？将训练顺序倒过来，同一规则能否继续起作用？',indent=False)
head('实验设置')
sub('数据集的选取')
para('先对原六域无回放实验逐域比较。下表列出该域首次学完和学完 F 后的 Macro-F1。分数取 2026、2027、2028 三个种子的平均值，降幅按首次分数减末次分数计算。')
hist=[read(P.parent/'history'/g/'matrices.json')['scores_percent']['seq'] for g in G];data=[]
for i,k in enumerate(['A · CWRU','B · JNU','C · UESTC','D · Ottawa','E · PU','F · SEU']):
 row=[k]
 for h in hist:
    pre,post=[mean(r['macro_f1'][q][i] for r in h.values()) for q in [i,5]]
    row.extend([fm(pre),fm(post),fm(pre-post) if i<5 else '—'])
 data.append(row)
tab(['原数据域','工况初训','F 后','降幅','同主题初训','F 后','降幅'],data,[1.4,1,.8,.8,1.15,.8,.8])
para('A、C、D 在两种划分下初训分数都超过 80，随后均大幅回落，作为观察灾难性遗忘的主要对象。B 的初训分数较低，保留 600、800、1000 rpm 这一组，观察加强回放会不会让本来就不容易学的新域表现更差。')
para('E 在工况留出下也下降了 41.12 分。但该组 E 需要训练 115586 个窗口，其余五域合计 57179 个窗口。一轮训练时 E 的更新次数过多，容易将训练时长和域差异的影响混在一起。本次暂去掉 E，保留原始采样率仅 5.12 kHz、训练与测试工况分开的 F。F 原来排在最后，表中的横线表示没有后续观测，另在反序实验中测量它的遗忘。')
sub('本次采用的五个数据域')
settings=[('A','0、1、2、3 HP','12 / 48',149),('B','600、800、1000 rpm','50',12),('C','800 至 1400 rpm，四档','20',80),('D','变速 A 至 D，各三次','200',60),('F','20_0 训练，30_2 测试','5.12',10)]
tab(['域','工况','采样率\n(kHz)','记录','训练窗','验证窗','测试窗'],[[k,c,h,n,*counts(0,k)] for k,c,h,n in settings],[.4,2.35,.9,.6,.85,.85,.85])
note('上表列工况留出组。同主题组仅 A、D 的窗数不同，依次为 23347 / 5445 / 6105 和 4620 / 4620 / 4620。两组共用 311 条原始记录。各域按原清单划分后重采样至 12 kHz，每窗 2048 点，步长 512 点，逐窗标准化。')
sub('设备及训练参数',True)
para('本实验在单卡 NVIDIA GeForce RTX 5060 Laptop GPU 上完成。Python 3.9.25，PyTorch 2.5.1，CUDA 11.8。采用 WDCNN，参数量 54005，卷积层、BatchNorm 和五分类输出层由各数据域共用。测试时不给定数据源编号。')
para('每个域训练 1 个 epoch，采用 Adam 优化器，学习率 0.001。切换域时保留模型参数和 BatchNorm 统计量，重新建立优化器。每次取 64 个新窗口，另抽取 m 个旧窗口，一起算交叉熵并更新一次。末批不足 64 个时按实际窗口数折算。')
sub('旧样本的保留与回放')
para('训练完一个域后，从该域的训练窗口和原缓存中按域、类别轮流分配名额。组内按随机优先级保留，合计不超过 256 个窗口，信号占 2 MiB。回放时从缓存均匀有放回抽取。各方法采用相同的当前域训练顺序和缓存，回放数较少时取同一随机序列的前几项。')
tab(['每批旧窗口 m','0','4','8','16','32','64'],[['占混合批次','0%','5.88%','11.11%','20.00%','33.33%','50.00%']],[1.6]+[1]*6)
sub('新旧域差异及动态回放')
para('进入新域时，在每个类别中随机抽取至多 128 个训练窗口。将单边功率谱去掉直流项，剩余频点等分为 32 段，每窗归一化。把同类窗口的平均频带能量分布与各旧域缓存中的同类分布比较，取以 2 为底的 Jensen–Shannon 散度的平方根。先在共有类别内平均，再对旧域等权平均，所得距离记为 d。')
para('m = 4 × round［m₀ × 2^（s × (d − 0.70) / 0.08） / 4］',indent=False,center=True,bold=True)
para('m 限定在 4 至 64。m₀ 取 16 或 32，正向 s 取 1，反向 s 取 −1。以正向 16 为例，d 由 0.70 增至 0.78，每批回放由 16 增至 32。反向 16 则减至 8。首域不回放，以后每次换域重新计算，域内保持不变。')
note('0.70 和 0.08 根据本轮训练信号的距离范围设置，未用测试成绩调节。选择旧窗口数时只读取训练信号及训练标签。验证集供离线比较各候选规则。')
sub('两种划分的区别')
para('例如在工况留出组，B 取 600 rpm 训练，800 rpm 验证，1000 rpm 测试。C 将 800 和 1200 rpm 用于训练，1000 rpm 验证，1400 rpm 测试。同主题跨来源组仍按原清单分记录，训练和测试允许出现相同转速。D 按第 1、2、3 次采集分别训练、验证和测试。')
head('实验结果')
sub('固定回放数量与动态回放的选择')
para('先在验证集比较各方案。末端均值取训练完 F 后五个域的平均 Macro-F1，学完均值取各域刚训练完时的平均值。两项各占一半，两个协议等权，计算综合分。固定与动态各选一个综合分最高的方案，再读取测试成绩。')
valrows=[]
for m in fixed+dyn:
 valrows.append([names[m]]+[fm(avg(m,k,j,O,'validation')) for j in [0,1] for k in ['final','learned']]+[fm(choice['score'][m])])
tab(['方案','工况末端','工况学完','同主题末端','同主题学完','综合分'],valrows,[1.1,1,1,1.2,1.2,.9],high=[1+(fixed+dyn).index(m) for m in [dy,fix]])
para(f'验证集上，固定回放以每批 {fix[1:]} 个旧窗口得分最高。四个动态方案中，{names[dy]}得分最高，综合分为 {choice["score"][dy]:.2f}。下表列出该规则在各阶段实际抽取的旧窗口数。')
sub('切换域时的差异及实际回放量')
tab(['组别','阶段','平均距离 d','每批旧窗口数\n三个种子','旧样本占比','全阶段旧窗\n平均抽取数'],[[['工况','同主题'][j],k,f'{mean(float(r["distance"]) for r in records(dy,j,k)):.4f}',' / '.join(map(str,ratios(dy,j,k))),f'{mean(float(r["fraction"]) for r in records(dy,j,k))*100:.1f}%',f'{mean(float(r["old"]) for r in records(dy,j,k)):.0f}'] for j in range(2) for k in O[1:]],[.83,.6,1,1.5,1,1.2],9,line=13)
note('三个种子依次为 2026、2027、2028。旧样本占比按全阶段实际抽取数计算。同一个窗口可被多次抽中。等量均匀组将每条动态训练序列的旧窗总数按新窗数分摊至 B、C、D、F，不参与选优。')
for j in range(2):
 sub(groups[j]+'（'+G[j]+'）',True)
 note('表中为三个种子的均值 ± 样本标准差。Macro-F1 按百分制计算，旧域末端只算 A 至 D。AF 为旧域末阶段之前的历史最高分减末次分数的均值，BWT 为末次分数减初训分数的均值。')
 comp(j)
 para(f'训练完 F 后，{names[dy]}的五域平均分较无回放{direction(avg(dy,"final",j)-avg("r0","final",j))}，旧域平均分{direction(avg(dy,"old",j)-avg("r0","old",j))}。五个域刚学完时的平均分则{direction(avg(dy,"learned",j)-avg("r0","learned",j))}。')
 para(f'与固定 {fix[1:]} 相比，动态回放的末端均值{direction(avg(dy,"final",j)-avg(fix,"final",j))}。与等量均匀组相比，末端均值{direction(avg(dy,"final",j)-avg("equal","final",j))}，三个种子中有 {sum(diff(dy,"equal","final",j)>0)} 个较高。')
 sub('动态回放下的 Accuracy 阶段矩阵（%）')
 matrix(dy,j,'accuracy')
 note('行表示刚训练完的域，列表示固定的测试域。对角线上方是尚未训练该域时的测试结果，不计入遗忘。')
 chart(j)
sub('各数据域学完时及学完 F 后的变化',True)
parts=[]
for j in range(2):
 for k in O:
  parts.append([['工况','同主题'][j],k]+[fm(mean(cell(m,j,t,k))) for m in ['r0',fix,dy] for t in [k,'F']])
tab(['组别','域','无回放\n初训','无回放\n末端','固定 64\n初训','固定 64\n末端','反向 16\n初训','反向 16\n末端'],parts,[.9,.46]+[1]*6,9)
note('各列为测试集上的 Macro-F1。F 为最后一域，初训和末端取自同一个模型。')
para(f'以工况留出组的 C 为例，无回放时刚学完为 {mean(cell("r0",0,"C","C")):.2f}，学完 F 后只剩 {mean(cell("r0",0,"F","C")):.2f}。采用动态回放后，初训为 {mean(cell(dy,0,"C","C")):.2f}，末端仍有 {mean(cell(dy,0,"F","C")):.2f}。这种初训分数接近、末端相差很大的情况，能够直接看出回放对旧域的作用。')
para(f'工况留出组的 B 则不同。采用动态回放后，其初训分数由 {mean(cell("r0",0,"B","B")):.2f} 降至 {mean(cell(dy,0,"B","B")):.2f}，末端为 {mean(cell(dy,0,"F","B")):.2f}。只比较初训和末端之差会低估该域的问题。')
sub('动态回放与等量均匀回放的逐次对照')
tab(['顺序','组别','2026','2027','2028','平均差值','旧窗总数均值'],[[o,['工况','同主题'][j],*[f'{z:+.2f}' for z in diff(dy,'equal','final',j,o)],f'{mean(diff(dy,"equal","final",j,o)):+.2f}',f'{avg(dy,"old_windows",j,o):.0f}'] for o in orders for j in range(2)],[1,1,.85,.85,.85,1.1,1.45])
note('差值取动态组减等量均匀组的末端 Macro-F1。正值表示动态分配较高。两组每个种子回放的旧窗口总数完全相同。反序结果见下页。')
sub('改变训练顺序后能否保持原来的效果',True)
para('将训练顺序改为 F→D→C→B→A。仍使用原顺序验证集选出的固定 64 和反向 16。每次切换时按当前缓存重算距离，原有的四个回放数不直接沿用。')
for j in range(2):
 sub(groups[j]+'（反序）');comp(j,R)
 para(f'无回放时，F 的 Macro-F1 由 {mean(cell("r0",j,"F","F",o=R)):.2f} 降至 {mean(cell("r0",j,"A","F",o=R)):.2f}。学完 A 后，固定 64 在 F 上为 {mean(cell(fix,j,"A","F",o=R)):.2f}，反向 16 为 {mean(cell(dy,j,"A","F",o=R)):.2f}。')
sub('反序训练各阶段的实际回放量')
tab(['进入域','工况距离','每批旧窗数','同主题距离','每批旧窗数'],[[k]+[item for j in range(2) for item in [f'{mean(float(r["distance"]) for r in records(dy,j,k,R)):.4f}',' / '.join(map(str,ratios(dy,j,k,R)))]] for k in R[1:]],[.7,1,1.3,1.1,1.3])
para(f'反序两组取平均，动态回放比固定 64 的末端分数{direction(avg(dy,"final",None,R)-avg(fix,"final",None,R))}，比等量均匀组{direction(avg(dy,"final",None,R)-avg("equal","final",None,R))}。反序改变了每个域前面的旧域组成，也改变了末端测量前各域又经历了多少次训练。')
sub('相同回放总量下，差异较大时多回放还是少回放',True)
para('原顺序下，正向 16 平均回放 7876 个旧窗口，反向 16 平均回放 9977 个。为分开这两个因素，在主实验完成后补做一次等量对照。原有验证集选择保持不变。')
para('每条序列仍用反向 16 的实际回放总量。一组按后四个域的新窗口数均匀分配。一组按正向 16 算出各批的回放量，再同比例缩放到相同总量。最后一组直接使用反向 16。前两组需要预先知道全程总数，只用于离线对照。')
sub('不同分配方式的末端 Macro-F1')
tab(['顺序','组别','等量正向','等量均匀','反向 16','反向减正向'],[[o,['工况','同主题'][j],*[ms(vals(m,'final',j,o)) for m in ['up_equal','equal',dy]],f'{mean(diff(dy,"up_equal","final",j,o)):+.2f}'] for o in orders for j in range(2)],[.88,.8,1.16,1.16,1.16,1.13],9)
sub('各阶段实际回放量（折合每 64 个新窗口）')
tab(['顺序','组别','方案','第 2 域','第 3 域','第 4 域','第 5 域'],[[o,['工况','同主题'][j],label,*[f'{mean(float(r["per64"]) for r in records(m,j,k,o)):.1f}' for k in o[1:]]] for o in orders for j in range(2) for m,label in [('up_equal','等量正向'),(dy,'反向 16')]],[1,.9,1.1,1,1,1,1],9)
note('按每个种子的实际抽取数折算后取平均，包含末批。因此个别数值为小数。第 2 至第 5 域在原顺序依次为 B、C、D、F，在反序依次为 D、C、B、A。')
for o,tag in zip(orders,['原顺序','反序']):
 a=diff(dy,'up_equal','final',None,o);b=diff(dy,'up_equal','learned',None,o)
 para(f'{tag}下，同一划分和种子逐一比较，反向分配有 {sum(a>0)} 次末端分数高于正向分配。两种划分取平均，反向组末端分数{direction(mean(a))}，刚学完时的均值{direction(mean(b))}。')
head('实验结论')
para(f'（1）在本次五域实验中，回放少量旧数据就能改善遗忘。原顺序下两种划分取平均，每批只加入 4 个旧窗口，五域末端 Macro-F1 就从 {avg("r0","final"):.2f} 提高到 {avg("r4","final"):.2f}。增加到 8 个后为 {avg("r8","final"):.2f}。从 8 个增加到 32 个，分数只相差 {avg("r32","final")-avg("r8","final"):.2f} 分。',indent=False)
para(f'（2）在所试范围内，如果以验证综合分为准，固定取 64 个旧窗口。新旧样本各占一半，原顺序测试的末端均值为 {avg(fix,"final"):.2f}。反序下为 {avg(fix,"final",None,R):.2f}，仍高于所选动态方案。64 是这次搜索的上限，不能据此确定继续增加是否还有收益。',indent=False)
para(f'（3）希望减少回放时，在原顺序可先按反向 16 训练。以 d 为 0.70 时配 16 个旧窗为起点，差异每增大 0.08，回放量减半。原顺序下进入 B、C、D、F 时实际分别配 8 至 16、16 至 20、24 至 28、16 个旧窗。每条序列平均回放 {avg(dy,"old_windows"):.0f} 次，较固定 64 的 {avg(fix,"old_windows"):.0f} 次减少 {(1-avg(dy,"old_windows")/avg(fix,"old_windows"))*100:.1f}%，末端分数低 {avg(fix,"final")-avg(dy,"final"):.2f} 分。',indent=False)
para('（4）同样的回放总量，反向 16 在原顺序的六次对照中都高于均匀分配。顺序倒过来，只有两次较高。再与等量正向组对比，反向 16 在原顺序高 1.44 分，反序低 1.38 分。单凭频谱距离的大小，还不能确定增加或减少回放哪一种更好。',indent=False)
sub('总结')
para('以本轮 ABCDF 为例，固定 64 作为分数基线，反向 16 作为节省回放量的方案，保留等量均匀组作为对照。若事先不知道训练顺序，现有结果不足以给出一条通用的距离调节规则。')
head('问题讨论',False)
para('B 在原顺序与反序中的差异不同。工况留出下，进入 B 时的距离从约 0.75 变为 0.63，每批回放由 8 至 12 个变为 28 个。B 一共只有 22 次更新。训练新域的难易程度、各域更新次数和 BatchNorm 统计量都会影响结果。旧窗口抽取次数的减少不能直接换算成训练时间或显存的节省。')
para('筛选数据域参考了原六域测试成绩。两种划分共用数据源，F 的训练与验证取同一记录的不同时段，测试取另一工况。只有三个种子和两个顺序，结论限于本次五域实验。')
head('以下内容为训练日志')
sub('附录　完整阶段矩阵与运行记录')
sub('运行参数及检查情况')
tab(['项目','本次记录'],[['实验日期','2026 年 12 月 13 日'],['训练顺序','含补充对照，ABCDF 12 种，FDCBA 5 种'],['环境','Python 3.9.25，NumPy 2.0.1，SciPy 1.13.1'],['训练参数','Adam，lr = 0.001，新窗 64，每域 1 轮，缓存 256'],['随机种子','2026、2027、2028，启用确定性算法'],['原始信号',f'{qa["sources"]} 条，逐个校验 SHA-256 及各划分窗口数'],['阶段及评估记录',f'{qa["stage_rows"]} 条训练记录，{qa["evaluation_rows"]} 条验证与测试记录'],['实际执行',f'{qa["models"]} 个阶段检查点，{qa["unique_steps"]} 次参数更新']],[1.2,3.3],10)
note('同一组内训练过程完全相同的阶段共用检查点，训练日志中 source 一栏指向实际执行的方案。实际执行次数已去掉共用阶段的重复计数。')
sub('可训练层参数及 BatchNorm 状态')
tab(['网络层','输入→输出','卷积核 / 步长','含 BN 参数','BN 通道'],[['卷积 1','1→16','64 / 16','1072','16'],['卷积 2','16→32','3 / 1','1632','32'],['卷积 3','32→64','3 / 1','6336','64'],['卷积 4','64→64','3 / 1','12480','64'],['卷积 5','64→64','3 / 1','12480','64'],['全连接 1','192→100','—','19500','100'],['全连接 2','100→5','—','505','—'],['合计','—','—','54005','340']],[1.05,1,1.2,1.2,.85],9.5)
note('每个卷积层后接 BN、ReLU、最大池化。六个 BN 层的运行均值、方差及批次计数随权重保存。各阶段测试按 eval 模式进行。')
cpu=read(P/'CPU_check.json');assert all(all(a['same_cm'].values()) for a in cpu.values())
para('本机 PyTorch 启动时提示安装包未列出 sm_120 架构。此次 CUDA 训练及测试均执行完成。另将种子 2026 在两种划分下的动态组末阶段权重转至 CPU 复测，十张混淆矩阵逐项一致。该项复核仅针对推理结果。')
sub('原顺序各方案测试记录',True)
tab(['方案','旧窗总数\n两组平均','工况末端','工况 AF','同主题末端','同主题 AF'],[[names[m],f'{avg(m,"old_windows"):.0f}']+[ms(vals(m,k,j)) for j in range(2) for k in ['final','af']] for m in fixed+dyn+['equal']],[1,1,1.15,1.15,1.15,1.15],8.8,high=(6,8))
note('固定及动态各组在读取测试分数前已按验证集完成选择。加粗为选出的两组。等量均匀组在离线条件下知道动态组的全程预算，只用于比较回放时间的安排。')
sub('固定回放量与末端分数的关系')
f,axes=plt.subplots(1,2,figsize=(7.5,3.15))
for j,ax in enumerate(axes):
 for key,label,c in [('final','末端均值','#2d62a0'),('learned','学完均值','#15806b'),('af','平均遗忘','#b54421')]:
  a=[vals(m,key,j) for m in fixed];ax.errorbar(range(6),list(map(mean,a)),yerr=list(map(st.stdev,a)),marker='o',capsize=2,ms=4,lw=1.4,label=label,color=c)
 ax.set_ylim(0,90);ax.set_title(groups[j],fontsize=10);ax.set_xticks(range(6),[m[1:] for m in fixed]);ax.set_xlabel('每 64 个新窗配入的旧窗数');ax.grid(axis='y',alpha=.25);ax.spines[['top','right']].set_visible(False)
axes[0].legend(fontsize=7,ncol=3,loc='lower center');fig(f,3,'固定回放组测试结果。横轴按候选值排列，误差线为种子间样本标准差。')
para('固定回放由 0 增到 4 时，两个协议的末端分数上升最明显。继续增加回放量，工况留出组在 8 个旧窗之后出现回落，同主题组也有波动。因而不宜按回放量的大小直接推断遗忘能降低多少。')
for j in range(2):
 sub('动态回放阶段矩阵（'+groups[j]+'）',True)
 for key,title in [('macro_f1','Macro-F1（%）'),('macro_recall','Macro-Recall（%）'),('loss','测试集平均交叉熵损失')]:
  sub(title);matrix(dy,j,key)
 sub('末阶段逐类 Recall（%）')
 def recall(k,i):
  v=[mat[O,j,s][dy]['F'][k]['recall'][i] for s in seeds];return '—' if v[0] is None else ms([z*100 for z in v])
 tab(['域','正常','内圈','外圈','滚动体','复合故障'],[[k]+[recall(k,i) for i in range(5)] for k in O],[.5]+[1]*5,9,line=13)
 note('横线表示该域的测试集中没有此类。Macro-F1 与 Macro-Recall 只平均该域有真实样本的类别。输出始终为五类。')
sub('原顺序动态回放训练日志（种子 2026）',True)
for j in range(2):
 sub(groups[j]);rs=[records(dy,j,k)[0] for k in O]
 tab(['域','新窗','旧窗','更新数','训练损失','训练准确率','验证 F1','测试窗'],[[r['stage'],r['new'],r['old'],r['updates'],f'{float(r["train_loss"]):.4f}',f'{float(r["train_acc"])*100:.2f}',f'{float(r["val_f1"])*100:.2f}',counts(j,r['stage'])[-1]] for r in rs],[.4,.85,.8,.75,1,1.16,.92,.84],9)
note('训练损失和准确率在当前混合批上计算，验证 F1 取当时新域的 Macro-F1。准确率及 F1 已乘 100。其余种子及方案保留在同目录的训练日志中。')
sub('旧域 AF 与 BWT 的阶段变化')
f,axes=plt.subplots(1,2,figsize=(7.5,2.9))
for j,ax in enumerate(axes):
 for m,c in [('r0','#788691'),(dy,'#b54421')]:
  for key,style in [('af','-'),('bwt','--')]:
   v=[mean(value(mat[O,j,s][m],O[:i])[key] for s in seeds) for i in range(2,6)];ax.plot(range(4),v,style,marker='o',color=c,lw=1.35,ms=4,label=names[m]+' '+key.upper())
 ax.set_ylim(-100,100);ax.axhline(0,lw=.6,color='gray');ax.set_xticks(range(4),[k+' 后' for k in O[1:]]);ax.grid(axis='y',alpha=.2);ax.set_title(groups[j],fontsize=10);ax.spines[['top','right']].set_visible(False)
axes[0].legend(ncol=4,fontsize=7.5,loc='lower center',bbox_to_anchor=(1,-.37),frameon=False);fig(f,4,'各阶段只计算此前学过的旧域，以 Macro-F1 的百分点表示。')
note('原始记录在项目的“持续学习 / 五域回放”目录。训练日志.csv 可定位逐批损失与权重，各阶段评估.csv 保留混淆矩阵，逐种子结果.csv 汇总每条序列。')
doc.save(out);print(out)
