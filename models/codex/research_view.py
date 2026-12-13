"""Build a portable local report. All observations are embedded, no network required."""
import json

import pandas as pd
from research_data import CONDITIONS, DATA, OUT

PAGE = r"""<!doctype html><html lang="ja"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>予測に効く情報は競技で変わるか ｜ レース予測研究</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f2f5f6;color:#122e40;font:15px/1.72 system-ui,"Yu Gothic",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1130px;margin:auto;padding:26px 18px 52px}header{background:#102c40;color:white;padding:34px 38px;border-radius:14px;border-top:5px solid #38baa8}small,footer,.note{color:#466174;font-size:13px}header small{color:#a5e5df;letter-spacing:.13em;font-weight:700}
h1{font-size:clamp(23px,3vw,35px);line-height:1.45;margin:12px 0}header p{margin:8px 0;color:#d6e5ee}section{margin:20px 0;padding:24px 30px;background:white;border:1px solid #dae4ea;border-radius:14px;break-inside:avoid}
h2{font-size:21px;margin:0 0 9px}h3{font-size:16px;margin:24px 0 5px}b{color:#006b65}a{color:#006b77}p{margin:9px 0}.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin-top:16px}.grid div{padding:17px 20px;background:#e1efef;border-radius:10px}.grid strong{font-size:23px;display:block;line-height:1.25}
.controls{display:flex;gap:16px;flex-wrap:wrap;margin:16px 0}label{font-size:12px;color:#42576a;font-weight:bold}select{display:block;margin-top:5px;padding:7px 25px 7px 9px;color:#12394c;font:14px system-ui;background:white;border:1px solid #8aa6b4;border-radius:5px}
table{border-collapse:collapse;width:100%;min-width:640px;text-align:right;font-size:14px}th,td{padding:10px;border-bottom:1px solid #e3ebef}th{color:#36586c;background:#f1f6f8;font-weight:650}td:first-child,th:first-child{text-align:left;font-weight:600}.scroll{overflow:auto}
td strong{font-size:17px}.bad{color:#a23c1f}.good{color:#00685e}td small{display:block;font-size:11px}
svg{display:block;width:100%;height:auto;min-width:560px;font:13px system-ui}#msg{background:#f2f6f9;padding:10px 15px;border-left:4px solid #098779}
@media(max-width:690px){section,header{padding:17px}.grid{grid-template-columns:1fr}.grid strong{font-size:20px}main{padding:12px}}@media print{body{background:white}header{color:#123}header small,header p{color:#456}main{padding:0}section{padding:14px}select{border:0}}
</style>
<main><header><small>MOTORSPORT RESEARCH　 /　2022 — 2026</small>
<h1>同じ情報を抜くと、予測誤差は<br>4つの競技で同じように変わるか</h1>
<p>F1　・　WRC　・　フォーミュラE　・　NASCAR Cup<br>442戦　／　413開催　／　11,507出走　／　7つの学習条件</p></header>
<div class="grid"><div>選手・チームを同時に除外<strong>+70.55% ｜ F1</strong>単戦得点の平均絶対誤差</div>
<div>同じ条件での変化<strong>+5.61% ｜ FE</strong>F1との差は64.94ポイント</div>
<div>会場を除外したNASCAR<strong>5年中5年で悪化</strong>単戦得点の誤差は平均+0.87%</div></div>
<section><h2>01　入力を除いたときの変化</h2>
<p>各条件で4シリーズをまとめて再学習し、同じ大会・出走者で全項目版と比較。セル下段は開催週末を単位とする95%区間。</p>
<div class="controls"><label>評価期間<select id="period"><option value="all">2022〜26年 全期間</option><option value="development">2022〜25年</option><option value="replay">2026年 再現</option></select></label>
<label>評価指標<select id="metric"><option value="points_mae">単戦得点 MAE</option><option value="brier">表彰台 Brier</option><option value="log_loss">表彰台 対数損失</option><option value="hit">上位3人的中率</option></select></label></div>
<p class="note" id="direction"></p><div class="scroll"><table id="matrix"></table></div>
<p class="note">全項目版は指標の実測値。除外条件は全項目版からの変化。最後の2行は追加分析。選手とチームを両方除くと、同一大会の全員が同じ予測になる。</p>
<h3>除外条件を切り替えて年度別の変化を比較</h3>
<div class="controls"><label>除外する情報<select id="condition"></select></label></div>
<div class="scroll" id="annual"></div><p id="msg"></p>
</section>
<section><h2>02　シーズン中盤からの予測</h2>
<p>中盤の出走履歴と残りの日程を使い、後半戦の累積得点と順位を予測。下表は5シーズンの平均絶対誤差。単純な獲得点の累計を使い、公式プレーオフ等のリセットは含めていない。</p>
<div class="controls"><label>シーズン指標<select id="measure"><option value="final_points_mae">最終累積得点</option><option value="trajectory_points_mae">各戦終了時の累積得点</option><option value="round_points_mae">各戦の加点</option><option value="final_rank_mae">最終順位</option><option value="trajectory_rank_mae">各戦終了時の順位</option></select></label></div>
<div class="scroll"><table id="season"></table></div><p class="note">表の値は誤差そのもの。小さいほど高精度。中盤までの実績はどの条件でも合算する。</p>
<h3>選手別に予測と実績を追う</h3>
<div class="controls"><label>競技<select id="series"></select></label><label>年<select id="year"></select></label><label>ドライバー<select id="driver"></select></label><label>比較対象<select id="omit"></select></label></div>
<div class="scroll" id="trajectory"></div><p class="note" id="end"></p>
</section>
<section><h2>03　結果の読み方</h2>
<p><b>シリーズ差を検出したのは、選手・チームの一括除外と、会場を除いた単戦得点。</b> 主分析の4群×2指標にHolm補正を適用。車両世代・配点方式の結果から、車両性能やルール全般の影響は判定できない。</p>
<p>この研究は保有データでの予測への寄与を測る。チーム資金、車体の空力、勾配、特定チームへの規則改定の影響は未測定。フォーミュラEの配点方式は対象期間に変化がなく、同シリーズ内で変更の効果を特定できない。</p>
<a href="README.md">研究報告書</a>　<a href="effects.csv">指標と区間</a>　<a href="heterogeneity.csv">競技間の検定</a>　<a href="robustness.csv">設定変更時の比較</a></section>
<footer>Codex　｜　研究用共通モデル　｜　2026年12月12日　｜　データ埋め込み済み</footer></main>
<script>
const data=DATA_HERE;
const $=id=>document.getElementById(id);
const series={f1:"F1",wrc:"WRC",formula_e:"FE",nascar:"NASCAR"};
const labels={venue:"会場",people:"選手＋チーム",vehicle:"車両世代",rules:"配点方式",team:"チームのみ",driver:"選手のみ"};
const keys=Object.keys(series), conditions=Object.keys(labels), years=[2022,2023,2024,2025,2026];
const colors=["#0d5b97","#b94a1b","#008276","#7956a2"];
const signed=(x,n=2)=>(x>0?"+":"")+x.toFixed(n);
function options(id,obj){$(id).replaceChildren(...Object.entries(obj).map(([k,v])=>new Option(v,k)))}
function table(id,title,lines){$(id).innerHTML="<thead><tr>"+[title,...Object.values(series)].map(t=>"<th>"+t+"</th>").join("")+"</tr></thead><tbody>"+lines.map(row=>"<tr>"+row.map(v=>"<td>"+v+"</td>").join("")+"</tr>").join("")+"</tbody>"}
function plot(where,xs,sets,unit,reverse=false,zero=true){
 const vs=sets.flatMap(s=>s.v),mx=Math.max(...vs,zero?0:-Infinity),mn=Math.min(...vs,zero?0:Infinity);
 const gap=Math.max(.01,(mx-mn)*.10),hi=mx+gap,lo=mn-gap;
 const x=i=>94+730*i/Math.max(1,xs.length-1), y=v=>reverse?60+201*(v-lo)/(hi-lo):261-201*(v-lo)/(hi-lo);
 let svg='<svg viewBox="0 0 870 310" role="img" aria-label="'+unit+'">';
 for(let i=0;i<=4;i++){let v=lo+(hi-lo)*i/4;
 svg+='<path d="M94 '+y(v)+'H824" stroke="#dfebef"/><text x="79" y="'+(y(v)+5)+'" text-anchor="end" fill="#466174">'+v.toFixed(2)+'</text>'}
 if(lo<0&&hi>0)svg+='<path d="M94 '+y(0)+'H824" stroke="#617d8b" stroke-dasharray="5 4"/>';
 xs.forEach((v,i)=>{svg+='<text x="'+x(i)+'" y="289" fill="#466174" text-anchor="middle">'+v+'</text>'});
 sets.forEach(({name,v},i)=>{let c=colors[i];svg+='<text x="'+(95+i*175)+'" y="26" fill="'+c+'" font-weight="700">● '+name+'</text><polyline stroke="'+c+'" stroke-width="2.6" fill="none" points="'+v.map((z,j)=>x(j)+','+y(z)).join(" ")+'"/>';
 v.forEach((z,j)=>{svg+='<circle cx="'+x(j)+'" cy="'+y(z)+'" r="4" fill="'+c+'"><title>'+name+' / '+xs[j]+'　'+z.toFixed(3)+unit+'</title></circle>'})});
 $(where).innerHTML=svg+"</svg>";
}
function race(){
 const m=$("metric").value, hit=m==="hit",unit=hit?"pt":"%", period=$("period").value;
 const selected=data.effects.filter(r=>r.metric===m&&r.period===period);
 const row=(c,k)=>selected.find(r=>r.condition===c&&r.series===k);
 $("direction").textContent=(hit?"的中率はポイント差。プラスが改善":"誤差の相対変化率（%）。プラスが悪化")+"。赤は悪化、緑は改善。";
 table("matrix","抜いた項目",[["全項目版",...keys.map(k=>{let v=row("venue",k).full;return hit?(100*v).toFixed(2)+"%":v.toFixed(5)})],...conditions.map(c=>[labels[c],...keys.map(k=>{let r=row(c,k);return '<strong class="'+((hit?-1:1)*r.change>0?"bad":"good")+'">'+signed(r.change)+unit+'</strong><small>'+signed(r.low)+" 〜 "+signed(r.high)+'</small>'})])]);
 const c=$("condition").value;
 plot("annual",years,keys.map(k=>({name:series[k],v:years.map(t=>{const r=data.annual.find(a=>a.year===t&&a.condition===c&&a.series===k);return 100*r["d_"+m]/(hit?1:r[m+"_full"])})})),unit);
 const test=data.tests.find(t=>t.condition===c&&t.metric===m);
 $("msg").textContent="グラフは全5年の"+labels[c]+"除外による変化（"+unit+"）。"+(test?"全期間のシリーズ差はHolm補正後 p = "+test.holm.toFixed(4)+"。"+(test.primary?"主分析8検定。":"追加分析4検定。"):"この指標は補助評価。");
}
function season(){
 const m=$("measure").value;
 table("season","除外条件",["full",...conditions].map(c=>[labels[c]||"全項目版",...keys.map(k=>data.seasons.find(r=>r.series===k&&r.condition===c)[m].toFixed(3))]));
 trajectory()
}
function roster(){
 const r=data.paths[$("series").value][$("year").value];$("driver").replaceChildren(...r.map((a,i)=>new Option(a.name,String(i))));trajectory();
}
function trajectory(){
 const r=data.paths[$("series").value][$("year").value][+$("driver").value],m=$("measure").value,c=$("omit").value;
 const rank=m.includes("rank"), unit=rank?"位":"点",i=rank?2:m==="round_points_mae"?0:1;
 const values=[r.actual[i],r.full[i],r[c][i]],names=["実績","全項目版",labels[c]+"除外"];
 plot("trajectory",r.rounds.map(z=>"R"+z),values.map((v,j)=>({name:names[j],v})),unit,rank,!rank);
 $("end").textContent="後半戦の推移（"+unit+"）。最終戦時点　"+values.map((v,j)=>names[j]+" "+v[v.length-1].toFixed(rank?0:2)+unit).join("　／　");
}
options("condition",labels);options("omit",labels);options("series",series);options("year",Object.fromEntries(years.map(t=>[t,t])));
$("year").value="2026";$("series").value="nascar";
for(let id of ["condition","period","metric"])$(id).onchange=race;
for(let id of ["year","series"])$(id).onchange=roster;
for(let id of ["driver","omit"])$(id).onchange=trajectory;
$("measure").onchange=season;race();roster();season();
</script></html>"""


def build():
    def read(name):
        return pd.read_csv(OUT/(name+".csv"))
    data = dict(effects=read("effects").to_dict("records"),tests=read("heterogeneity").to_dict("records"),
                annual=read("year_checks").query("scope=='only'").to_dict("records"),
                seasons=read("season_effects").to_dict("records"),paths={})
    archive=pd.read_csv(DATA/"races.csv",dtype={"driver_id":str},low_memory=False)
    keys=["series","season","driver_id"]
    names=archive.drop_duplicates(keys,keep="last").set_index(keys).driver
    trajectories={}
    for key in CONDITIONS:
        f=pd.read_csv(OUT/key/"trajectories.csv",dtype={"driver_id":str})
        trajectories[key]=dict(list(f.sort_values("round").groupby(keys)))
    for index,actual in trajectories["full"].items():
        s,y,d=index
        obj=dict(name=names.loc[index],rounds=actual["round"].tolist(),
                 actual=actual[["earned_points","earned_total","earned_rank"]].T.values.tolist())
        for key,t in trajectories.items():
            obj[key]=t[index][["predicted_points","predicted_total","predicted_earned_rank"]].round(4).T.values.tolist()
        data["paths"].setdefault(s,{}).setdefault(str(y),[]).append(obj)
    for group in data["paths"].values():
        for drivers in group.values():
            drivers.sort(key=lambda r:r["actual"][2][-1])
    js=json.dumps(data,ensure_ascii=False,separators=(",",":"),allow_nan=False).replace("<",r"\u003c")
    (OUT/"report.html").write_text(PAGE.replace("DATA_HERE",js),encoding="utf8")


if __name__=="__main__":
    build()
