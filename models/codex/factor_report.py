"""Render the Japanese report using ReportLab and Meiryo. Run from models/codex."""
import csv
from pathlib import Path
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont

base=Path('output/factorial')
path=Path('output/pdf/race_study.pdf')
path.parent.mkdir(exist_ok=True,parents=True)
for font,fn in [('j','meiryo'),('b','meiryob')]:
    fm.registerFont(TTFont(font,'C:/Windows/Fonts/'+fn+'.ttc',subfontIndex=0))
doc=canvas.Canvas(str(path),pagesize=A4,invariant=True)
doc.setTitle('レース予測で選手とチームの情報はどこまで重なるか')
doc.setAuthor('Race prediction study | Codex')
W,H=A4
ink='#112D43'
blue='#155D81'
green='#007969'
pale='#E8F5F1'
muted='#496477'
line='#CEDDE3'
red='#AC4931'
names={'f1':'F1','wrc':'WRC','formula_e':'FE','nascar':'NASCAR'}
order=list(names)
data={}

def read(name):
    if name not in data:
        with (base/(name+'.csv')).open(encoding='utf-8-sig') as f:
            data[name]=list(csv.DictReader(f))
    return data[name]

def val(file,s,key,**filters):
    item,=[r for r in read(file) if r['series']==s and all(r[k]==v for k,v in filters.items())]
    return float(item[key])

def effect(s,k,t,key='pct',m='points_mae',file='effects'):
    return val(file,s,key,metric=m,term=t,kind=k)

def ex(s,key='pct',m='points_mae',file='effects'):
    return effect(s,'excess','driver_team',key,m,file)

def put(x,y,t,sz=10,color=ink,font='j',align='left',limit=520):
    t=str(t)
    width=fm.stringWidth(t,font,sz)
    if width>limit: sz*=limit/width
    assert sz>=7,(sz,t)
    doc.setFont(font,sz)
    doc.setFillColor(HexColor(color))
    {'left':doc.drawString,'right':doc.drawRightString,'center':doc.drawCentredString}[align](x,H-y,t)

def rule(x,y,xx,yy,color=line,w=.6):
    doc.setStrokeColor(HexColor(color))
    doc.setLineWidth(w)
    doc.line(x,H-y,xx,H-yy)

def rect(x,y,w,h,color):
    doc.setFillColor(HexColor(color))
    doc.rect(x,H-y-h,w,h,fill=1,stroke=0)

def para(y,txt,sz=10.3,x=42,width=509,color=ink):
    for p in txt.split('|'):
        row=''
        for ch in p:
            if fm.stringWidth(row+ch,'j',sz)>width and ch not in '、。）」％）':
                put(x,y,row,sz,color)
                row=''
                y+=sz*1.72
            row+=ch
        put(x,y,row,sz,color)
        y+=sz*1.72
    return y

def top(i,tag,title,subtitle):
    rect(0,0,W,7,green)
    put(42,40,'MOTORSPORT    /    04      +      '+tag,9,green,'b')
    put(553,40,'2026.12.13     /     RETROSPECTIVE',8.5,muted,'b','right')
    put(40,86,title,22,ink,'b',limit=511)
    put(42,112,subtitle,10.2,muted,limit=510)
    rule(42,128,553,128)
    rule(42,793,553,793)
    put(42,813,'F1    /    WRC    /    FORMULA E    /    NASCAR CUP          共通モデルによる比較研究',8,muted)
    put(553,813,f'0{i}    /    06',9,green,'b','right')
    doc.bookmarkPage(str(i))
    doc.addOutlineEntry(title,str(i))

def sub(y,t):
    rect(42,y-11,3.4,13,green)
    put(53,y,t,12,ink,'b')

def tab(y,labels,rows,widths,hi=(),h=24):
    assert sum(widths)==511
    for i,row in enumerate([labels]+rows):
        x=42
        rect(x,y,511,h,ink if i==0 else ('#EFF5F7' if i%2 else '#F9FBFC'))
        for j,(v,w) in enumerate(zip(row,widths)):
            bold=j==0 or j in hi or i==0
            put(x+7 if not j else x+w-7,y+h*.66,v,9.1,'#FFFFFF' if not i else green if j in hi else ink,
                'b' if bold else 'j','right' if j else 'left',w-12)
            x+=w
        y+=h
    rule(42,y,553,y)
    return y

def box(y,head,txt,h=77):
    rect(42,y,511,h,pale)
    put(55,y+21,head,11,green,'b')
    end=para(y+41,txt,9.7,55,484)
    assert end<=y+h+7,(end,y+h)

def end():
    doc.showPage()

def fmt(a): return f'{a:+.2f}'

top(1,'FINDINGS','選手とチームの情報はどこまで重なるか','4競技・442戦の同じ出走者を、5つの情報群の全32通りで比較した。')
box(146,'片方ずつ外すと見えない差が、両方を外すと現れた',
    'F1の単戦得点の平均絶対誤差は、選手情報を外すと7.39%、チーム情報を外すと0.53%増えた。両方を外すと71.62%増え、個別の増加率の合計を63.70ポイント上回った。')
sub(255,'単戦得点の誤差変化率と、同時に除いたときの超過分')
rows=[[names[s],fmt(effect(s,'single','driver'))+'%',fmt(effect(s,'single','team'))+'%',
       fmt(effect(s,'both','driver_team'))+'%',fmt(ex(s))] for s in order]
tab(270,['競技','選手を除く','チームを除く','両方を除く','超過分（pt）'],rows,[85,103,108,102,113],(4,))
para(410,'超過分 ＝ 両方を除いた変化率 − 選手だけを除いた変化率 − チームだけを除いた変化率。',9.3,color=muted)
sub(450,'超過分の推定値と95%区間　｜　単位はパーセントポイント')
xx=lambda t:132+t*3.36
for k in range(0,81,20):
    rule(xx(k),472,xx(k),604,muted if k==0 else line)
    put(xx(k),620,k,8,muted,'j','center')
for i,s in enumerate(order):
    y=489+33*i
    low,v,high=[ex(s,k) for k in ('low','pct','high')]
    put(42,y+3,names[s],10,ink,'b')
    rule(xx(low),y,xx(high),y,green,2)
    for t in (low,high):rule(xx(t),y-4,xx(t),y+4,green,1.4)
    doc.setFillColor(HexColor(ink))
    doc.circle(xx(v),H-y,3.4,fill=1,stroke=0)
    put(552,y+3,f'{v:.2f}   [{low:.2f}, {high:.2f}]',9,ink,'j','right')
para(654,'4競技の差は、得点誤差と表彰台確率の両方で確認した（各Holm補正後 p = 0.0032）。得点ではF1が最大でNASCARが続く。WRCとFEの差は明確でない。')
para(725,'正の超過分は、一方がなくても他方が予測に役立つ状況と整合する。選手の能力と車両性能が勝敗を何割ずつ決めるかは推定していない。モデルの非線形性も寄与する。',10,color=muted)
end()


top(2,'DESIGN','競技間で揃えた条件と、残る違い','共通の入力定義・学習器・締切規則・評価指標を使用した。')
sub(156,'時系列での検証　｜　2019〜2026年の681戦、18,156出走')
para(182,'2019〜21年を学習と補正の準備に使い、2022〜26年を1年ずつ評価した。各年の最初の締切より前の過年度データで4競技をまとめて学習し、同年中は結果の履歴だけ更新した。名簿は実際の出走者が既知と仮定した。')
tab(244,['競技','評価戦','出走数','地図あり','高低差','勾配'],[
 ['F1','115','2,345','111','82','49'],['WRC','66','676','53','17','17'],['FE','81','1,744','43','7','7'],
 ['NASCAR','180','6,742','122','25','24']],[91,81,89,93,78,79])
para(388,'WRCは最上位クラス、FEはシーズン終了年、NASCARはCup。高低差と勾配は参考集計のみ。',9.2,color=muted)
sub(428,'5群の全組み合わせで再学習')
for i,(k,v) in enumerate([('選手','過去の得点・相対順位・完走・経験・会場との相性'),
 ('チーム','所属先の得点・同僚比較・チーム別タイム差・技術世代間の変化'),
 ('車両','技術世代・公表仕様の区分・供給元別タイム差'),
 ('会場','コース種別・路面・長さ・過去の地図から求めた形状'),
 ('規則','配点方式の変更・中間得点・ボーナスなどの配点詳細')]):
    y=457+25*i
    put(43,y,k,10.2,green,'b')
    put(128,y,v,10.2)
    rule(42,y+8,553,y+8)
para(601,'複数群にまたがる特徴は、どれかを外すと一緒に外した。残したのは出走数、過去の配点規模、ラウンド、進捗など。除外後の特徴から順位予測も再作成した。全項目時の候補は順位70列、得点128列。シリーズ名や個人IDの直接入力、当該戦の予選順位は使わない。')
box(683,'評価単位を出走者からレースへ揃えた',
    '単戦得点は予測と実績の絶対差、表彰台は確率と0・1の結果の二乗差。各戦で出走者を平均し、競技内で各戦を等しく重み付けした。どちらも小さいほど良い。')
end()

top(3,'SENSITIVITY','モデルや評価年を変えたときの再現性','単独の除外、全順序での平均、別の学習器という3つの見方を照合した。')
sub(157,'各群だけを除いた単戦得点MAEの変化率（%）')
groups=['driver','team','vehicle','venue','rules']
for y,kind in [(173,'single'),(354,'shapley')]:
    if kind=='shapley':sub(338,'全120通りの除外順で平均した寄与（全項目の誤差に対する%）')
    tab(y,['競技','選手','チーム','車両','会場','規則'],
        [[names[s]]+[fmt(effect(s,kind,g)) for g in groups] for s in order],[91,84,84,84,84,84],(1,2))
para(499,'WRCの車両群は単独ではほぼゼロだが、他の情報を外した状態も含めて平均すると6.95%になる。寄与の合計は5群すべてを除いたときの変化率に等しい。小さな負値は除外時の改善を示す。',9.8)
sub(560,'選手とチームの同時除外による超過分（pt）')
tab(577,['競技','得点・主モデル','1年ずつ除外した範囲','得点・Ridge','表彰台・主モデル'],
    [[names[s],f'{ex(s):.2f}',f'{ex(s,"leave_min"):.2f} 〜 {ex(s,"leave_max"):.2f}',
      f'{ex(s,file="linear/effects"):.2f}',f'{ex(s,m="brier"):.2f}'] for s in order],[74,101,138,88,110],(1,),22)
para(715,'年を外す操作は採点対象のみ。線形モデルでも両指標で競技差が残る（補正後 p = 0.003）。一方、WRCの得点の超過分は0.36から10.06に変わり、数値の大きさは学習器に依存した。',9.9)
end()

top(4,'MECHANISM','WRCで小さく見えた差を追う','選手とチームの情報を抜いた後も、メーカー別の走行履歴が残る。')
sub(159,'メーカー別のタイム差を残すか、外すか　｜　単戦得点MAE（点）')
cols=['full','manufacturer','driver_team','dt_without_make','dt_without_specs']
tab(177,['競技','全項目','計時のみ除外','選手＋チーム除外','さらに計時除外','代わりに仕様除外'],
    [[names[s]]+[f'{val("controls",s,"points_mae",condition=c):.3f}' for c in cols] for s in order],
    [72,63,86,99,94,97],(3,4))
para(318,'「計時」はメーカー別の過去タイム差3列。「仕様」は車両群の残りの列。右端2列は選手とチームを除いた同じ状態から別々に比較した。',9.5,color=muted)
box(360,'WRCではメーカー別の計時履歴を追加で除くと、誤差が1.39点増えた',
    '95%区間は1.18〜1.61点。選手・チーム情報が残る場合の増加は0.002点。計時履歴は選手、機材、運営のすべてを反映する。メーカー固有の技術力には換算できない。')
sub(473,'移籍と同一供給元の比較で、選手とチームを切り分ける')
tab(491,['競技','移籍件数','移籍後のMAE','選手除外時','同一供給元の組数','得点差の誤差増分'],
    [[names[s],int(val('movers',s,'n',definition='org',window='3')),
      f'{val("movers",s,"mae_full",definition="org",window="3"):.2f}',
      f'{val("movers",s,"mae_driver",definition="org",window="3"):.2f}',
      '対象なし' if s=='wrc' else f'{val("suppliers",s,"n",definition="org"):,.0f}',
      '推定不能' if s=='wrc' else f'{val("supplier_intervals",s,"value",contrast="driver"):+.3f}']
      for s in order],[73,68,91,77,101,101])
para(636,'移籍は前後各3戦を比較。WRCは7件・6人と少ない。右端は同じ供給元を使う異なる組織間で、1台あたり得点差の予測から選手情報を外したときの誤差増分。NASCARでは0.45点増えた（95%区間 0.27〜0.62点）。',10)
para(710,'WRCではトヨタの関連名義をまとめると独立した比較が残らない。供給元はF1ではエンジン、FEではパワートレイン、WRCとNASCARではメーカーに対応させた。',9.8,color=muted)
end()

top(5,'FORECASTS','単戦、年間得点、順位変動で結論が分かれる','同じ全項目モデルを、予測対象ごとに単純な基準と比較した。')
sub(155,'単戦得点と表彰台確率　｜　全競技で基準より誤差が小さい')
tab(171,['競技','得点MAE','直近成績','Brier','均等確率'],
   [[names[s]]+[f'{val("baselines",s,k):.{n}f}' for k,n in [('mae_full',3),('mae_recent',3),('brier_full',4),('brier_equal',4)]] for s in order],
   [89,108,108,103,103],(1,3),22)
para(302,'得点の基準は直近6出走の平均をわずかに平滑化した値。表彰台の基準は3を出走者数で割った確率。',9.2,color=muted)
sub(339,'中盤からの年間予測　｜　5シーズンの平均絶対誤差')
def season(s,k,c='full'): return val('season',s,k,condition=c)
tab(355,['競技','累積推移（点）','最終得点','直近4戦基準','選手・チーム除外時','最終順位'],
    [[names[s],f'{season(s,"trajectory_points_mae"):.2f}',f'{season(s,"final_points_mae"):.2f}',
    f'{val("season_check",s,"baseline"):.2f}',f'{season(s,"final_points_mae","driver_team"):.2f}',
    f'{season(s,"final_rank_mae"):.2f}'] for s in order],[76,93,78,83,113,68],(2,),22)
para(488,'直近4戦の得点ペースを延長した基準に対し、最終得点の誤差が小さかったのはF1で5年中2年、WRCで4年、FEとNASCARで5年。除外時の列は最終得点を示す。',9.8)
sub(545,'前戦からの順位変動　｜　順位不変の基準が全競技で優位')
def rank(s,k): return val('rank_moves',s,k,condition='full')
tab(562,['競技','変動MAE','不変のMAE','方向一致率','不変の一致率'],
   [[names[s],f'{rank(s,"step_mae"):.3f}',f'{rank(s,"still_mae"):.3f}',f'{rank(s,"step_direction")*100:.1f}%',
   f'{rank(s,"still_direction")*100:.1f}%'] for s in order],[89,108,108,103,103],(2,4),22)
para(696,'中盤の時点から後半を一括予測。方向は上昇・横ばい・下降の3区分。順位は累積獲得点順で同点同順位。大会固有の順位リセットやタイブレークを含む公式順位とは異なる。途中参戦者が中盤に未登録なら予測得点をゼロとした。',9.8)
end()

top(6,'EVIDENCE','証拠の強さと適用範囲','結果はこのデータと評価条件で得た予測上の差を示す。')
sub(159,'地図がある329戦に絞っても、形状とメーカーの組み合わせは不確か')
tab(175,['競技','地図あり','MAE変化率','95%下限','95%上限'],
    [[names[s],int(val('coverage',s,'races',metric='points_mae',contrast='mapped'))]+[
     f'{val("coverage",s,k,metric="points_mae",contrast="mapped"):+.3f}%' for k in ('value','low','high')] for s in order],
      [89,108,108,103,103],(2,),22)
para(309,'カーブ密度、最長直線相当距離と過去ペースの積、似た形状での成績と情報量を追加した。地図は過去開催に対応づけた近似で、改修や公表時点を完全に検証できない。',9.8)
sub(374,'精度と解釈を混同しないための検査')
para(401,'① 主分析は5群の単独除外、10組の超過分、形状との組み合わせ追加の計16比較を2指標で評価。競技差の32検定をHolm補正した。通過したのは選手とチームの超過分の2件。')
para(466,'② 競技・年ごとに連続3開催を循環抽出し9,999回再集計。同一開催の複数戦をまとめ、条件間の対応を維持した。区間は個別の95%区間。学習からやり直した場合のばらつきは含まない。')
para(531,'③ 英国4法人の8決算期と実測例を調査。売上高、規制上限、レース後の車検値は、事前に比較可能な開発予算や実出力と定義が違う。利用可能な出走台数の履歴を加えても単戦得点の改善は確認できなかった。')
box(607,'結論を適用できるのは、保存された出走名簿を前提とする過去データ',
    '同じ評価期間は開発にも繰り返し使われた。独立した将来検証や因果推定は含まない。4競技間の違いには参加者数、配点、収録率、学習データの構成も関係し得る。')
para(717,'再現資料　output/factorial/README.md と audit.json に実行手順、結果表、コード、入力の照合記録を収録。データ原典は shared/data/races.csv、地図・計時は field/SOURCES.md、決算・実測例は accounts.csv と evidence.csv の出典欄を参照。',9.2,color=muted)
end()
doc.save()
print(path)
