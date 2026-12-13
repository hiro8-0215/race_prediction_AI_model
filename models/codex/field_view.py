"""Offline condition comparison and historical route lookup."""
import json
import pandas as pd
from field_data import OUT


def data():
    events=pd.read_csv(OUT/'routes.csv').query('season>=2022')
    columns=['series','season','round','circuit','last_date','density','straight','relief','grade']
    db={'events':json.loads(events[columns].to_json(orient='records'))}
    for key,folder in [('4',OUT),('3',OUT/'threshold3')]:
        p=folder/'no_sampling'
        effects=pd.read_csv(p/'effects.csv').query('period=="all" and metric in ["points_mae","brier"]')
        tests=pd.read_csv(p/'heterogeneity.csv')
        db[key]=effects.merge(tests[['condition','metric','holm']],on=['condition','metric']).to_dict('records')
    return db


HTML="""<!DOCTYPE html><html lang="ja"><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>コース形状と計時履歴｜4競技比較</title>
<style>
body{font:16px/1.65 system-ui,sans-serif;color:#183245;max-width:1060px;margin:auto;padding:4vw;background:#f5f6f3}
header{border-top:5px solid #164552;padding:18px 0}h1{font-size:clamp(22px,3.4vw,38px);margin:8px 0}h2{font-size:20px}
section{background:white;padding:2% 3%;border:1px solid #d4e1df;border-radius:12px;margin-bottom:18px}
select{font:inherit;color:#183245;background:#fff;padding:6px;margin:4px 6px 4px 0;max-width:100%;border:1px solid #95abb2;border-radius:6px}
.scroll{overflow:auto}table{width:100%;white-space:nowrap;border-collapse:collapse}td,th{padding:7px 10px;border-bottom:1px solid #dae5e4;text-align:right;font-variant-numeric:tabular-nums}td:first-child,th:first-child{text-align:left}
svg{width:100%;min-width:650px}small,footer{color:#456171}a{color:#005c75}p{margin:8px 0}
</style>
<header><small>比較研究 03　／　2022–26年　442戦　11,507出走</small><h1>コース形状と過去のタイム差は予測に役立つか</h1>
各情報を外して再学習したときの誤差変化率。正の値は悪化、負の値は改善を示します。</header>
<section><h2>4競技の比較</h2>
<select id="condition" aria-label="除外項目"></select>
<select id="metric" aria-label="評価指標"><option value="points_mae">単戦得点 MAE</option><option value="brier">表彰台確率 Brier</option></select>
<select id="angle" aria-label="角度の閾値"><option value="4">4° 基本設定</option><option value="3">3° 感度分析</option></select>
<div class="scroll" id="plot"></div>
<div class="scroll"><table><thead><tr><th>競技</th><th>全項目</th><th>除外後</th><th>変化率</th><th>個別95%区間</th></tr></thead><tbody id="detail"></tbody></table></div>
<p id="info"></p><small>横線は開催週末単位の95%区間。角度の切り替えは形状の3条件で利用できます。検定数は設定間で異なります。</small></section>
<section><h2>予測に参照した過年度のコース</h2>
<select id="series" aria-label="競技"></select><select id="year" aria-label="年"></select>
<p>基本設定での幾何学的な推定値です。WRCは複数の計時区間をまとめています。高低差と勾配は参考値で、学習から除きました。空欄は未取得を示します。</p>
<div class="scroll"><table><thead><tr><th>戦</th><th>会場キー</th><th>前回開催</th><th>カーブ/km</th><th>最長直線相当 m</th><th>高低差 m</th><th>勾配 P95 %</th></tr></thead><tbody id="events"></tbody></table></div></section>
<footer><a href="README.md">報告書</a>　<a href="comparison.csv">追加前後</a>　<a href="team_changes.csv">技術世代の前後</a>　<a href="SOURCES.md">出典</a></footer>
<script>
const db=DATA_SLOT,by=x=>document.getElementById(x)
const groups={geometry:'形状すべて',bends:'カーブ密度',line:'直線相当距離',team_time:'チーム計時と世代変化',make_time:'メーカー計時',change:'世代変化のみ',clock:'計時すべて',previous:'第3段階の追加13項目'}
const names={f1:'F1',wrc:'WRC',formula_e:'フォーミュラE',nascar:'NASCAR'}
for(const [k,v] of Object.entries(groups))by('condition').add(new Option(v,k))
for(const [k,v] of Object.entries(names))by('series').add(new Option(v,k))
for(let y=2026;y>=2022;y--)by('year').add(new Option(y,y))
const pct=v=>(v>0?'+':'')+v.toFixed(3)+'%'
function draw(){
 const c=by('condition').value,m=by('metric').value
 by('angle').disabled=!['geometry','line','bends'].includes(c)
 if(by('angle').disabled)by('angle').value='4'
 const rows=db[by('angle').value].filter(r=>r.condition===c&&r.metric===m)
 const scale=Math.max(...rows.flatMap(r=>[Math.abs(r.low),Math.abs(r.high)]))*1.08,x=v=>475+270*v/scale
 let svg='<svg viewBox="0 0 800 226" role="img" aria-label="誤差変化率の95%区間">'
 for(const a of [-1,-.5,0,.5,1])svg+='<path d="M'+x(a*scale)+' 12v175" stroke="'+(a?'#dfe9ec':'#3a6470')+'"/><text x="'+x(a*scale)+'" y="211" text-anchor="middle">'+(a*scale).toFixed(2)+'%</text>'
 by('detail').innerHTML=rows.map((r,i)=>{
  const y=33+i*44,color=r.change>0?'#ad4024':'#08736d'
  svg+='<text x="6" y="'+(y+5)+'">'+names[r.series]+'</text><line x1="'+x(r.low)+'" x2="'+x(r.high)+'" y1="'+y+'" y2="'+y+'" stroke="'+color+'" stroke-width="3"/><circle cx="'+x(r.change)+'" cy="'+y+'" r="6" fill="'+color+'"/>'
  return '<tr><th>'+names[r.series]+'</th><td>'+r.full.toFixed(5)+'</td><td>'+r.omitted.toFixed(5)+'</td><td style="color:'+color+'"><b>'+pct(r.change)+'</b></td><td>'+pct(r.low)+' ～ '+pct(r.high)+'</td></tr>'
 }).join('')
 by('plot').innerHTML=svg+'</svg>'
 by('info').textContent='競技間の差の検定で、Holm補正後の p 値は '+rows[0].holm.toFixed(4)+' です。'
 by('events').innerHTML=db.events.filter(r=>r.series===by('series').value&&r.season==by('year').value).map(r=>'<tr><td>'+r.round+'</td><td>'+r.circuit+'</td><td>'+(r.last_date||'')+'</td>'+[r.density,r.straight,r.relief,r.grade].map(v=>'<td>'+(v==null?'':v.toFixed(2))+'</td>').join('')+'</tr>').join('')
}
for(const k of ['series','year','metric','condition','angle'])by(k).onchange=draw
draw()
</script></html>"""

if __name__=='__main__':
    (OUT/'report.html').write_text(HTML.replace('DATA_SLOT',json.dumps(data(),allow_nan=False)),encoding='utf8')
