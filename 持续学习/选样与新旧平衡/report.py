from review import *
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
root=P.parents[1]/'报告';out=root/'ABCDF选样与新旧知识平衡实验报告.docx'
doc=Document(root/'ABCDF五域经验回放训练报告.docx')
body=doc._element.body
for node in list(body):
 if node.tag!=qn('w:sectPr'):body.remove(node)
for key,rel in list(doc.part.rels.items()):
 if rel.reltype in [RT.IMAGE,RT.HYPERLINK]:doc.part.drop_rel(key)
doc.core_properties.title='持续学习——选样与新旧知识平衡';doc.core_properties.author='';doc.core_properties.last_modified_by=''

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

O,R=prev.orders
G=prev.G
methods=read(P/'run/config.json')['methods']
b,w,h,c=methods
names=dict(zip(methods,['随机 50%','随机 20%','频谱 50%','频谱 20%']))
summary=rows(P/'逐种子结果.csv');cov=rows(P/'覆盖诊断.csv');qa=read(P/'复核.json')
choice=read(P/'run/frozen.json')
titles=['工况留出','同主题跨来源']
def fmt(x):return f'{x:.2f}'
def ms(x):return f'{st.mean(x):.2f}±{st.stdev(x):.2f}'
def vals(m,key,o=O,g=None,split='test'):
 return [float(r[key]) for r in summary if r['order']==o and r['method']==m and r['split']==split and (g is None or r['protocol']==g)]
def avg(*args):return st.mean(vals(*args))
def delta(a,x,key,o=O,g=None):return np.asarray(vals(a,key,o,g))-vals(x,key,o,g)
def summarytab(o,g):
 tab(['方案','末端均值','刚学完','旧域末端','AF','BWT'],[[names[m]]+[ms(vals(m,key,o,g)) for key in ['final','learned','old','af','bwt']] for m in methods],[1,1,1,1,1,1.16],8.7)
def dist(tag,field,a):return st.mean(float(r[tag+'_'+field]) for r in a)
def relative(t,a):return 100*(1-dist('herd',t,a)/dist('rand',t,a))
incoming=[r for r in cov if r['domain']==r['after']]
para('持续学习——旧样本选取与新旧知识平衡',21,1,space=10,line=34)
sub('摘要')
para('上次实验主要考虑每批应当回放多少个旧窗口。本次保留固定 64 的训练条件，进一步考虑两个问题。缓存只留 256 个窗口，选哪些信号更有代表性？训练新域时，适当降低旧样本在损失中的占比，能否保留旧知识，同时让新域学得更好？')
para(f'将同一域、同一类别的平均频谱作为选样依据。与随机选取相比，旧样本首次入库的平均频谱误差下降 {relative("error",incoming):.1f}%。原顺序下，旧样本损失占一半时，五域末端 Macro-F1 由 {avg(b,"final"):.2f} 变为 {avg(h,"final"):.2f}。')
para(f'保留随机选样，将旧样本损失占比从 50% 降至 20%，原顺序下新域刚学完的平均分从 {avg(b,"learned"):.2f} 变为 {avg(w,"learned"):.2f}，旧域末端由 {avg(b,"old"):.2f} 变为 {avg(w,"old"):.2f}。')
head('实验设置',False)
para('沿用 A 组 CWRU、B 组 JNU、C 组 UESTC、D 组 Ottawa 及 F 组 SEU。原顺序为 A→B→C→D→F，反序为 F→D→C→B→A。分别按工况留出、同主题跨来源训练，种子为 2026、2027、2028。')
tab(['方案','域、类别内的选样方式','每批新窗','每批旧窗','旧样本损失占比'],[[names[m],'随机优先级' if m in [b,w] else '逐个逼近平均频谱',64,64,'50%' if m in [b,h] else '20%'] for m in methods],[1,1.75,.89,.89,1.35],9.5)
note('首域无回放。末批按实际新窗口数配入同样多的旧窗口。四组的初始权重、新窗口顺序、缓存分组配额及回放位置一致，各方法的信号缓存均为 2 MiB。')
head('旧样本如何选取')
para('原实验按域和类别轮流分配缓存名额，组内按随机优先级保留。本次只改动组内样本的选取方式。仍将各振动信号统一到 12 kHz，每窗 2048 点，步长 512 点，逐窗标准化。')
sub('逐个逼近平均频谱')
para('去掉单边功率谱的直流项，把其余 1024 个频点等分成 32 段。各段能量除以总能量，得到窗口的频带能量分布。对同一域同类的训练窗口取平均，记作 μ。')
para('第一个窗口取与 μ 最接近的。第二个窗口从剩余窗口中选，要求两个窗口的平均频谱尽量接近 μ。依次往下选，直到用完该组的名额。后面新域加入，旧组配额减少时，从原来保留的序列末尾依次去掉窗口。')
para('以工况留出组的 A 为例，首次入库时正常、内圈、外圈和滚动体各存 64 个窗口。以后只从保留的窗口中取样，训练时不能回头读取已离开的域。')
sub('新旧样本的损失怎么计算')
para('两组均将 64 个新窗口和 64 个旧窗口拼成一批，共用一次前向计算。先分别取新、旧两组的平均交叉熵。为使总权重保持不变，按下式计算损失。')
para('L = (1 − α) L新 + α L旧',center=True,bold=True,indent=False)
para('α 取 0.50 或 0.20。后一组相当于单个旧窗口的权重是新窗口的四分之一。两组的旧样本数量相同，BatchNorm 都接收整批数据。')
sub('验证集选取结果')
tab(['指标']+[names[m] for m in methods],[['原顺序综合分']+[fmt(choice['scores'][m]) for m in methods]],[1.3,1,1,1,1],9.5)
note('沿用上次验证标准。末端五域均值、刚学完的五域均值各占一半。两种划分、三个种子等权。验证分数最高的仍为随机 50%。反序没有重新选取参数。')
head('实验结果')
sub('频谱更接近，是否覆盖了更多信号')
para('每次训练完一个域，检查它刚存入缓存的各个类别。比较所选窗口平均频谱与全部同类训练窗口平均频谱的欧氏距离。同时对每个训练窗口，计算它与缓存中最近的同类窗口之间的频谱距离，再取平均。两个距离均越小越好。')
def line(tag,a):
 return [tag,len(a)]+[f'{dist(u,key,a):.4f}' for key in ['error','nearest'] for u in ['rand','herd']]+[f'{dist(u,"records",a):.1f}' for u in ['rand','herd']]
tab(['域','组数','均值误差\n随机','均值误差\n频谱','最近距离\n随机','最近距离\n频谱','记录数\n随机','记录数\n频谱'],[line(k,[r for r in incoming if r['domain']==k]) for k in O]+[line('合计',incoming)],[.7,.7,1,1,1,1,.9,.9],8.8,high=[6])
note('按域、类别、划分、顺序和种子分别计算，再对各组取平均。记录数为缓存窗口来自多少条不同的原始记录。末域之后没有后续回放，故不入库。')
para(f'在 {len(incoming)} 组中，有 {sum(float(r["herd_error"])<float(r["rand_error"]) for r in incoming)} 组的均值误差减小，有 {sum(float(r["herd_nearest"])<float(r["rand_nearest"]) for r in incoming)} 组的最近距离减小。两项指标反映的问题不同。即使均值很接近，分布两端的振动信号也可能离所选窗口很远。')
sub('缓存缩减以后的情况')
end=[r for r in cov if r['after']==r['order'][-2]]
tab(['时点','均值误差\n随机','均值误差\n频谱','最近距离\n随机','最近距离\n频谱'],[[tag]+line(tag,a)[2:6] for tag,a in [('刚存入缓存',incoming),('进入末域前',end)]],[1.3,1,1,1,1],9)
note('进入末域前对仍在缓存中的四个域重新统计，最晚加入的一域此时刚刚入库。以上距离只作事后检查，不参与参数调整。')
for index,o in enumerate([O,R]):
 sub(('原顺序' if o==O else '反序')+'（'+'→'.join(o)+'）',True)
 note('表中为三个种子的均值 ± 样本标准差。各域等权，以 Macro-F1 百分制分数计。末端均值包含最后一个域，旧域末端只计前四个域。')
 for g,title in zip(G,titles):
  sub(title);summarytab(o,g)
 note('AF 为旧域此前最高分减末次分数的均值，BWT 为末次分数减初训分数的均值。AF 越小、BWT 越大，旧域保持得越好。')
 sub('更换选样方法后，哪些域发生了变化')
 def domain(m,k):return st.mean(100*read(q)[m][o[-1]][k]['macro_f1'] for q in (P/'run').glob(o+'*/test.json'))
 tab(['方案',*o],[[names[m]]+[fmt(domain(m,k)) for k in o] for m in [b,h]]+[['差值']+[f'{domain(h,k)-domain(b,k):+.2f}' for k in o]],[1.25,1,1,1,1,1],9.5)
 note('两种划分等权，均取末阶段测试成绩。差值按频谱 50% 减随机 50% 计算。')
 if index==0:
  para('保持旧样本权重不变，改用频谱选样以后，六次实验的五域末端分数都下降了。影响较大的是 A 和 C，分别下降 5.20 分和 4.25 分。D 和 F 的末端分数略有回升。')
 else:
  para('反过来先学 F，最后学 A，六次实验中有五次频谱选样得分较高。C 的变化尤其明显。它在两个顺序中都排第三位，在原顺序中下降 4.25 分，在反序中提高 4.67 分。')
 para(f'把两个划分放在一起看，随机选样时降低旧样本权重，刚学完的平均分变化 {np.mean(delta(w,b,"learned",o)):+.3f} 分，旧域末端变化 {np.mean(delta(w,b,"old",o)):+.2f} 分。')
head('如何兼顾新旧知识')
para('将初训和末端放在一起看。下表以随机 50% 为参照，同一顺序、划分和种子的两次实验相减，再按两种划分和三个种子取均值。')
tab(['顺序','方案','刚学完','旧域末端','五域末端','两项均提高'],[[o,names[m],*[f'{np.mean(delta(m,b,key,o)):+.2f}' for key in ['learned','old','final']],f'{sum((delta(m,b,"learned",o)>0)&(delta(m,b,"old",o)>0))} / 6'] for o in [O,R] for m in methods[1:]],[1,1,1,1,1,1.25],9.5)
note('最后一列统计五域刚学完的平均分和四个旧域的末端均值都提高的次数。')
sub('B 域刚学完和训练结束时的 Macro-F1')
tab(['方案','原序初训','原序末端','反序初训','反序末端'],[[names[m]]+[fmt(avg(m,k,o)) for o in [O,R] for k in ['B_new','B_end']] for m in methods],[1.1,1,1,1,1],10)
para('B 只有 1393 个训练窗口，一轮训练共更新 22 次。原顺序中，频谱 20% 将 B 的初训分数由 39.79 提高到 41.26，学完 F 后却从 17.89 降到了 15.06。只看 B 刚学完时的结果，容易高估减小旧样本权重的效果。')
f,axes=plt.subplots(1,2,figsize=(7.4,3.25))
for o,ax in zip([O,R],axes):
 for m,col in zip(methods[1:],['#3174a8','#c0532f','#278475']):
  x=delta(m,b,'learned',o);y=delta(m,b,'old',o)
  ax.scatter(x,y,s=14,color=col,alpha=.45);ax.scatter(x.mean(),y.mean(),color=col,s=42,marker='D',label=names[m])
 ax.axhline(0,color='#777777',lw=.7);ax.axvline(0,color='#777777',lw=.7);ax.set_title(o,fontsize=10)
 ax.set_xlabel('刚学完均值的变化');ax.set_ylim(-12,12);ax.set_xlim(-6,6);ax.spines[['top','right']].set_visible(False)
axes[0].set_ylabel('旧域末端的变化');axes[0].legend(fontsize=7,loc='lower left',frameon=False)
fig(f,1,'圆点为同种子差值，菱形为均值。右上方表示新旧两项同时提高。')
head('补充实验')
sub('直接按训练信号的覆盖范围选取旧样本')
para('主实验结束后，发现频谱平均值很接近，仍有许多窗口在缓存中找不到相似的样本。于是追加一组覆盖选样，旧样本损失占比保持为 50%。本组沿用原有测试划分，单独列出，不参与前面的验证集选取。')
para('每个域的每个类别随机取至多 256 个候选窗口。每加入一个窗口，重新计算该类所有训练窗口与已选窗口之间的最近频谱距离。选使平均最近距离最小的候选窗口。原有配额不变，缓存缩小时按入选先后保留。')
extra='cover100';names[extra]='覆盖 50%'
tab(['选样方法','均值误差','最近距离','覆盖记录数'],[[name]+[f'{dist(tag,k,incoming):.4f}' for k in ['error','nearest','records']] for name,tag in [('随机','rand'),('频谱均值','herd'),('覆盖','cover')]],[1,1,1,1],10)
note('三组均为第一次存入缓存时的平均值。覆盖选样使用了更多的候选比较计算，缓存大小和回放数量均未增加。')
sub('覆盖选样与随机选样的逐组对照')
tab(['顺序','划分','随机末端','覆盖末端','刚学完变化','旧域变化'],[[o,['工况','同主题'][j],*[ms(vals(m,'final',o,g)) for m in [b,extra]],*[f'{np.mean(delta(extra,b,k,o,g)):+.2f}' for k in ['learned','old']]] for o in [O,R] for j,g in enumerate(G)],[1,.92,1.24,1.24,1.14,1],9)
for o in [O,R]:
 dd=delta(extra,b,'final',o)
 para(f'{o} 顺序下，覆盖选样的平均末端分数为 {avg(extra,"final",o):.2f}，与随机选样相差 {dd.mean():+.2f} 分，六次中有 {sum(dd>0)} 次较高。平均遗忘由 {avg(b,"af",o):.2f} 变为 {avg(extra,"af",o):.2f} 个百分点。')
head('实验结论')
para('（1）只按平均频谱选取旧窗口，确实能使缓存均值更接近原数据。但在原顺序下，旧域末端分数比随机组低 2.46 分。改成反序后，旧域末端反而高 3.42 分。选样效果受训练顺序影响。',indent=False)
para('（2）旧样本损失由 50% 降至 20%，随机组在原顺序下刚学完的分数提高约 0.35 分，旧域末端降低约 0.99 分。反序刚学完的分数变化不到 0.01 分，旧域末端降低约 1.09 分。此次没有观察到降低旧样本权重能在两个顺序中同时改善新旧两项成绩。',indent=False)
para(f'（3）改成覆盖选样后，首次入库的平均最近距离从随机组的 {dist("rand","nearest",incoming):.4f} 变为 {dist("cover","nearest",incoming):.4f}。原顺序末端分数变化 {np.mean(delta(extra,b,"final",O)):+.2f} 分，反序变化 {np.mean(delta(extra,b,"final",R)):+.2f} 分。',indent=False)
sub('总结')
para('本轮保留按域和类别均衡分配、组内随机选样的固定 64 作为比较基线，旧样本损失占 50%。在本轮主实验中，它的原顺序验证综合分最高。反序的频谱均值组值得保留作顺序对照。')
head('问题讨论',False)
para('两个顺序中 C 都排在第三位，后面经过的训练域从 D、F 换成 B、A。与此同时，进入 C 之前的模型和缓存也变了。这次还不能确定究竟是哪一次域切换导致最后的差别。')
para('下一次可先固定 A→B→C 的全部训练过程，用同一模型和缓存分别接 D→F 和 F→D。比较 C 在每次切换前后的降幅，以及各类故障的召回率。两条路径的总训练量一致，可以单独观察后两个域顺序的作用。')
note('本轮仍为五域实验。两个划分共享原始信号，只有三个种子。没有加入大样本 PU 或独立的相似工况组，也没有使用新的独立测试集。')
head('以下内容为训练日志')
sub('附录　运行记录与检查情况')
tab(['项目','记录'],[['模型','WDCNN，54005 个参数，五类共享输出'],['环境','NVIDIA RTX 5060 Laptop GPU，PyTorch 2.5.1，CUDA 11.8'],['训练','每域 1 轮，重新建立 Adam，学习率 0.001'],['顺序与种子','ABCDF、FDCBA，均取 2026、2027、2028'],['主实验','随机与频谱均值选样，各配两种损失权重'],['追加实验','覆盖选样，旧样本损失占 50%'],['阶段记录',f'{qa["stage_rows"]} 条训练记录，{qa["evaluations"]} 条验证和测试记录'],['实际执行',f'{qa["checkpoints"]} 个阶段检查点，{qa["steps"]} 次模型更新']],[1,3.4],9.6)
note('主实验同一次序、划分和种子的四组共用首域模型。追加实验重新训练首域。PyTorch 提示当前安装包未列出 sm_120 架构，训练与测试均运行完成。')
para(f'重新训练随机 50% 组。两种顺序、两种划分、三个种子各有验证与测试两张矩阵。共 24 张，其中 {qa["matched_matrices"]} 张与上次固定 64 的记录逐项一致。')
sub('各方案末端分数（工况留出 / 同主题跨来源）')
tab(['顺序','方案','2026','2027','2028'],[[o,names[m]]+[' / '.join(fmt(vals(m,'final',o,g)[i]) for g in G) for i in range(3)] for o in [O,R] for m in methods+[extra]],[1,1.2,1.3,1.3,1.3],9)
note('逐批损失、所选旧窗口编号、混淆矩阵和缓存配额保存在项目“持续学习 / 选样与新旧平衡”目录。run 为主实验，extra 为看过主实验结果后追加的对照。')
doc.save(out)
print(out)
