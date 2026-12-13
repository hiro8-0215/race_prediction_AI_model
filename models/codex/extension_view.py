"""Generate a standalone, offline comparison and interval plot."""
import json
import pandas as pd
from extension_data import OUT

def bundle(root):
    effects = pd.read_csv(root/'effects.csv')
    tests = pd.read_csv(root/'heterogeneity.csv')
    return effects.merge(tests[['condition','metric','holm']],on=['condition','metric']).to_dict('records')


def main():
    data = json.dumps([bundle(OUT),bundle(OUT/'no_sampling')],allow_nan=False)
    (OUT/'report.html').write_text(PAGE.replace('DATA_SLOT',data),encoding='utf8')


PAGE = """<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>4競技の予測研究 | 追加項目の除外実験</title>
<style>
*{box-sizing:border-box}body{margin:auto;padding:4vw;max-width:1160px;background:#f5f6f2;color:#142639;font:16px/1.65 system-ui,sans-serif}
h1{font-size:clamp(23px,3.2vw,40px);line-height:1.35;margin:8px 0 16px}h2{font-size:20px}header{border-top:4px solid #183b53;padding-top:15px}small,footer{color:#455d6c}section{padding:20px 3%;margin:16px 0;background:white;border:1px solid #d6dfdf;border-radius:12px}select{padding:8px;background:white;color:#19394d;font-size:15px;border:1px solid #aabec8;border-radius:5px;max-width:100%}form{display:flex;gap:14px;flex-wrap:wrap}label{display:grid;font-size:13px;gap:4px}table{width:100%;border-collapse:collapse;white-space:nowrap}td,th{font-variant-numeric:tabular-nums;text-align:right;padding:10px 7px;border-bottom:1px solid #e6eeef}td:first-child,th:first-child{text-align:left}svg{display:block;min-width:630px;width:100%}.scroll{overflow-x:auto}a{color:#215e78}b{font-weight:680}
</style><header><small>CODEX　／　比較研究 02　　2022–2026　・　442戦</small>
<h1>どの情報を外すと予測誤差が変わるか</h1>
<p>各競技の全項目版を基準に、同じ情報群を除いて再学習。正の値は悪化、負の値は改善を示します。</p></header>
<section><form id="controls">
<label>除外する情報<select id="g"></select></label>
<label>指標<select id="m"><option value="points_mae">単戦得点 MAE</option><option value="brier">表彰台確率 Brier</option></select></label>
<label>得点モデルの候補列<select id="s"><option value="0">70%抽出（前回と同じ）</option><option value="1">全列</option></select></label>
<label>検証期間<select id="p"><option value="all">2022–26年</option><option value="development">2022–25年</option><option value="replay">2026年</option></select></label>
</form></section><section><h2 id="title"></h2><div class="scroll" id="plot"></div><div class="scroll"><table><thead><tr><th>競技</th><th>全項目</th><th>除外後</th><th>変化率</th><th>95%区間</th></tr></thead><tbody id="detail"></tbody></table></div>
<p id="note" aria-live="polite"></p><small>横線は開催週末を単位にした個別95%区間です。点は誤差変化率で、グラフの目盛りは選択条件によって変わります。全期間の検定は主分析8件、追加分析14件をそれぞれHolm補正しています。</small>
</section><footer>同じ開催を対応させた9,999回の再標本化。2026年は既知データの再検証です。<br>
<a href="README.md">研究報告書</a>　<a href="comparison.csv">前回からの変化</a>　<a href="stability.csv">年度・設定別の安定性</a>　<a href="SOURCES.md">データ出典</a></footer>
<script>
const db=DATA_SLOT,el=id=>document.getElementById(id)
const labels={length:'区間長と適性',spec:'車両の技術仕様',scale:'配点の詳細と過去の勝率との組合せ',previous:'追加した20項目すべて',exposure:'チームの勝率と配点差の組合せ',venue:'会場情報すべて',vehicle:'車両情報すべて',rules:'配点情報すべて',people:'選手とチームの履歴',team:'チーム履歴',driver:'選手履歴'}
const names={f1:'F1',wrc:'WRC',formula_e:'フォーミュラE',nascar:'NASCAR'}
for(const [key,label] of Object.entries(labels))el('g').add(new Option(label,key))
const pct=x=>(x>0?'+':'')+x.toFixed(3)+'%'
function draw(){
 const [g,m,s,p]=['g','m','s','p'].map(id=>el(id).value)
 const rows=db[s].filter(r=>r.period===p&&r.metric===m&&r.condition===g)
 const max=Math.max(...rows.flatMap(r=>[Math.abs(r.low),Math.abs(r.high)]))*1.1
 const x=v=>460+v*275/max
 let svg='<svg viewBox="0 0 800 242" role="img" aria-label="除外による相対誤差と95%区間">'
 for(const a of [-1,-.5,0,.5,1])svg+='<path d="M'+x(a*max)+' 15v185" stroke="'+(a?'#dfebed':'#587889')+'"/><text text-anchor="middle" x="'+x(a*max)+'" y="224" fill="#38505e">'+(a*max).toFixed(max<2?2:1)+'%</text>'
 el('title').textContent=labels[g]+'を除外した結果'
 el('detail').innerHTML=rows.map((r,i)=>{
  const y=39+i*46,color=r.change>0?'#b74426':'#036e71'
  svg+='<text x="6" y="'+(y+5)+'" fill="#173a51">'+names[r.series]+'</text><line x1="'+x(r.low)+'" x2="'+x(r.high)+'" y1="'+y+'" y2="'+y+'" stroke="'+color+'" stroke-width="3"/><circle cx="'+x(r.change)+'" cy="'+y+'" r="6" fill="'+color+'"/>'
  return '<tr><th>'+names[r.series]+'</th><td>'+r.full.toFixed(5)+'</td><td>'+r.omitted.toFixed(5)+'</td><td style="color:'+color+'"><b>'+pct(r.change)+'</b></td><td>'+pct(r.low)+' ～ '+pct(r.high)+'</td></tr>'
 }).join('')
 el('plot').innerHTML=svg+'</svg>'
 el('note').textContent=p==='all'?'競技間の変化率の差について、補正後の p 値は '+rows[0].holm.toFixed(4)+' です。':'期間別の値は参考集計です。'
}
el('controls').onchange=draw
draw()
</script></html>"""

if __name__=='__main__':
    main()
