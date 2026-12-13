"""Independent offline viewer of the stored comparisons."""
import csv,json
from pathlib import Path
p=Path('output/factorial')
def read(file):
    with (p/(file+'.csv')).open(encoding='utf8') as stream:
        return list(csv.DictReader(stream))
d={}
def put(series,c,metric,year,n):
    if c=='joint': return
    d.setdefault(metric,{}).setdefault(str(year),{}).setdefault(c,{})[series]=float(n)
for r in read('losses'):
    put(r['series'],r['condition'],r['metric'],0,r['loss'])
for file,fields in [('annual',['points_mae','brier']),('season',['trajectory_points_mae','final_points_mae','trajectory_rank_mae','final_rank_mae'])]:
    for r in read(file):
        for f in fields:
            put(r['series'],r['condition'],f,r.get('season',0),r[f])
for r in read('no_sampling/season_metrics') if (p/'no_sampling/season_metrics.csv').exists() else []:
    for f in ['trajectory_points_mae','final_points_mae','trajectory_rank_mae','final_rank_mae']:
        put(r['series'],r['condition'],f,r['season'],r[f])
for group in d.values():
    for cond in group.values():
        assert len(cond)==32 and all(len(stats)==4 for stats in cond.values())
html="""<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>4競技の比較実験</title>
<style>
body{background:#f4f7f8;color:#123249;font:15px/1.65 Meiryo,sans-serif;margin:auto;padding:4vw;max-width:970px}
h1{font-size:clamp(23px,3vw,33px);margin:.2em 0}h2{font-size:18px}
header{letter-spacing:.13em;font-weight:bold;font-size:12px;color:#007568}
a{color:#006f66}section{background:white;margin:18px 0;border:1px solid #d9e3e7;border-radius:12px;padding:20px}
select,button,label{display:inline-block;padding:7px 13px;background:#f1f6f7;border:1px solid #c2d2d8;color:#113147;font:inherit;border-radius:6px;margin:3px;cursor:pointer}
input{accent-color:#007569}label:has(:checked){background:#d6f0ea;border-color:#007569}table{width:100%;font-variant-numeric:tabular-nums;border-collapse:collapse}
th,td{text-align:right;padding:12px 6px;border-bottom:1px solid #d9e3e7;white-space:nowrap}th:first-child,td:first-child{text-align:left}
em{font-style:normal;font-size:13px;color:#506878}b{color:#007569}button{background:white}i{display:block;height:10px;position:absolute}div.track{height:10px;background:#eef2f4;position:relative;min-width:132px;border-left:1px solid #ddd}div.track:before{position:absolute;content:"";height:16px;top:-3px;border-left:1px solid #345;left:24%}
</style>
<header>RACE STUDY　 /　 2022 – 2026</header>
<h1>どの情報を抜くと、予測が変わるか</h1>
4競技を一緒に学習したモデルの全32条件を比較。チェックした情報とそれに依存する特徴を除いて再学習した結果です。
<section><b>除く情報</b><div id="groups"></div>
<p><select aria-label="評価指標" id="metric"><option value="points_mae">単戦得点 MAE</option><option value="brier">表彰台 Brier</option>
<option value="trajectory_points_mae">累積得点の推移 MAE</option><option value="final_points_mae">年間総得点 MAE</option>
<option value="trajectory_rank_mae">累積順位の推移 MAE</option><option value="final_rank_mae">年間最終順位 MAE</option></select>
<select aria-label="評価年" id="year"></select> <button id="reset">選択を解除</button></p>
<div style="overflow:auto" aria-live="polite" id="grid"></div>
<em>全項目を基準にした誤差の変化率。赤は悪化、緑は改善です。棒の縮尺は選択ごとに共通の最大値に合わせます。</em>
<p id="note"></p></section>
<section><h2>選手とチームを両方外したときの超過分</h2>
両方を外した誤差の変化率から、各群を単独で外した変化率を引いた値です。下表は上の選択にかかわらず、単戦得点の全期間を表示します。
<div style="overflow:auto" id="effect"></div>
<em>単位はパーセントポイント。区間は競技別の95%区間。Ridgeは同じ入力群で再学習した線形モデルです。</em></section>
<a href="../pdf/race_study.pdf">報告書 PDF</a>　<a href="effects.csv">全比較と区間</a>　<a href="tests.csv">競技差の検定</a>　<a href="schema.json">各条件の入力</a>
<script>
const db=__DATA__,stats=__STAT__, series={f1:'F1',wrc:'WRC',formula_e:'FE',nascar:'NASCAR'},q=id=>document.getElementById(id)
const fields={driver:'選手',team:'チーム',vehicle:'車両',venue:'会場',rules:'規則'}
q('groups').innerHTML=Object.entries(fields).map(([id,label],j)=>'<label><input type="checkbox" id="'+id+'" '+(j<2?'checked':'')+'>'+label+'</label>').join('')
function table(labels,rows){return '<table><thead><tr>'+labels.map(l=>'<th>'+l+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</tbody></table>'}
function draw(){
 const m=q('metric').value,old=q('year').value
 q('year').innerHTML=Object.keys(db[m]).map(y=>'<option value="'+y+'">'+(y==='0'?'全期間':y+'年')+'</option>').join('')
 q('year').value=old in db[m]?old:'0'
 const t=db[m][q('year').value],c=Object.keys(fields).filter(k=>q(k).checked).join('_')||'full'
 const delta=s=>100*(t[c][s]/t.full[s]-1),a=Object.keys(series),v=a.map(delta),scale=Math.max(.01,Math.max(...v)/75,-Math.min(...v)/23),n=m==='brier'?5:3
 q('grid').innerHTML=table(['競技','全項目','選択条件','変化率','← 改善　　悪化 →'],a.map(s=>{
 const x=delta(s),w=x/scale,color=x>0?'#ad462b':'#007568'
 return [series[s],t.full[s].toFixed(n),t[c][s].toFixed(n),'<b style="color:'+color+'">'+(x>0?'+':'')+x.toFixed(2)+'%</b>','<div class="track"><i style="left:'+(24+Math.min(0,w))+'%;width:'+Math.abs(w)+'%;background:'+color+'"></i></div>']}))
 q('note').textContent=['points_mae','brier'].includes(m)?'各レースを等重みで集計。単年の上下には大きな偶然変動があります。':'中盤から後半を一括予測し、年ごとに等重みで集計。順位は各戦の獲得点を累積した順位です。'
}
q('effect').innerHTML=table(['競技','主モデル','95%下限','95%上限','Ridge'],Object.keys(series).map(s=>[series[s],...stats[s].map(x=>x.toFixed(2))]))
q('reset').onclick=()=>{Object.keys(fields).forEach(k=>q(k).checked=false);draw()}
document.addEventListener('change',draw)
draw()
</script></html>"""
stats={}
for file,cols in [('effects',['pct','low','high']),('linear/effects',['pct'])]:
    for r in read(file):
        if (r['metric'],r['kind'],r['term'])==('points_mae','excess','driver_team'):
            stats.setdefault(r['series'],[]).extend(float(r[k]) for k in cols)
(p/'report.html').write_text(html.replace('__DATA__',json.dumps(d)).replace('__STAT__',json.dumps(stats)),encoding='utf8')
