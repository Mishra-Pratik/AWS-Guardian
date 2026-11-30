"use strict";

const pages = [
  ["overview", "Overview", "◫"], ["dataset", "Dataset explorer", "▤"],
  ["quality", "Data quality", "⌁"], ["preprocessing", "Preprocessing", "⇢"],
  ["timeseries", "Time-series analysis", "⌁"], ["anomalies", "Anomaly detection", "◉"],
  ["hybrid", "Hybrid detection", "◎"], ["health", "Sensor health", "♡"],
  ["explainability", "Explainability", "?"],
  ["reports", "Reports & export", "⇩"]
];
const sensors = {tempr:"Temperature",ap:"Atmospheric pressure",ws:"Wind speed",wd:"Wind direction",rh:"Relative humidity"};
const colors = {tempr:"#61b7a8",ap:"#b49ae4",ws:"#d7ad72",wd:"#86a9e8",rh:"#e17d82"};
const $ = (q) => document.querySelector(q);
const esc = (v) => String(v ?? "—").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;","\"":"&quot;","'":"&#39;"}[c]));
let current = "overview", datasetPage = 1, anomalyRows = [];

async function api(url, options) {
  const response = await fetch(url, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.message || `Request failed (${response.status})`);
  return data;
}
function nav() {
  $("#navigation").innerHTML = pages.map(([id,label,icon]) => `<a class="nav-link ${id===current?"active":""}" href="#${id}"><span class="nav-icon">${icon}</span>${label}</a>`).join("");
}
function table(rows, columns, cls="") {
  if (!rows?.length) return `<div class="empty-state">No records available.</div>`;
  return `<div class="table-wrap ${cls}"><table><thead><tr>${columns.map(c=>`<th>${esc(c.label)}</th>`).join("")}</tr></thead><tbody>${rows.map(row=>`<tr>${columns.map(c=>`<td>${esc(c.render?c.render(row[c.key],row):row[c.key])}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
}
function metric(label,value,note="") { return `<article class="metric-card"><div class="metric-label">${esc(label)}</div><div class="metric-value">${esc(value)}</div><div class="metric-foot">${esc(note)}</div></article>`; }
function windDirectionTrace(rows,key,name,color,width=1.6,xKey="obstime") {
  const x=[], y=[];
  let previousAngle=null, previousX=null;
  for(const row of rows||[]) {
    const raw=row[key];
    if(raw===null||raw===undefined||raw===""||!Number.isFinite(Number(raw))) {
      x.push(row[xKey]); y.push(null); previousAngle=null; previousX=null; continue;
    }
    const angle=((Number(raw)%360)+360)%360;
    if(previousAngle!==null&&Math.abs(angle-previousAngle)>180) {
      const numericX=typeof previousX==="number"&&typeof row[xKey]==="number";
      const before=Date.parse(previousX), after=Date.parse(row[xKey]);
      const gapX=numericX
        ? (previousX+row[xKey])/2
        : (Number.isFinite(before)&&Number.isFinite(after)
          ? new Date((before+after)/2).toISOString() : row[xKey]);
      x.push(gapX); y.push(null);
    }
    x.push(row[xKey]); y.push(angle);
    previousAngle=angle; previousX=row[xKey];
  }
  return {x,y,type:"scatter",mode:"lines",name,line:{color,width},connectgaps:false};
}
function chart(id, rows, x, y, label, color, extra=[]) {
  const el=document.getElementById(id); if(!el)return;
  if(!window.Plotly){el.innerHTML='<div class="chart-empty">Chart library failed to load.</div>';return;}
  if(!rows?.length){el.innerHTML='<div class="chart-empty">No readings available.</div>';return;}
  const traces=[y==="wd"?windDirectionTrace(rows,y,label,color,1.6,x):{x:rows.map(r=>r[x]),y:rows.map(r=>r[y]),type:"scatter",mode:"lines",name:label,line:{color,width:1.6},connectgaps:false}];
  extra.forEach(t=>traces.push(t));
  Plotly.react(el,traces,{margin:{l:45,r:15,t:12,b:40},paper_bgcolor:"rgba(0,0,0,0)",plot_bgcolor:"rgba(0,0,0,0)",font:{color:"#91a2b9",size:10},xaxis:{type:"date",gridcolor:"#24344b"},yaxis:y==="wd"?{range:[0,360],tickvals:[0,90,180,270,360],gridcolor:"#24344b"}:{gridcolor:"#24344b"},legend:{orientation:"h",y:1.15},hovermode:"x unified"},{responsive:true,displayModeBar:false});
}
async function renderOverview(d) {
  const latest=d.latest_readings||{}, det=d.detectors||{}, health=d.sensor_health||[];
  const alerts=await api("/api/anomalies?limit=5");
  const healthAverage=health.length?`${(health.reduce((sum,item)=>sum+Number(item.health_score||0),0)/health.length).toFixed(1)}/100`:"Unavailable";
  $("#pageContent").innerHTML=`<section class="status-banner"><div class="status-banner-icon">i</div><div><strong>Historical station record loaded · system ${esc(d.status)}</strong><p>${esc(d.message)} Measurement units require station documentation; readings are not rescaled.</p></div></section>
    <section class="metric-grid">${metric("Observations",Number(d.dataset?.row_count||0).toLocaleString(),`${esc(d.dataset?.start_time||"—")} to ${esc(d.dataset?.end_time||"—")}`)}${metric("Hybrid flags",det.anomaly_count==null?"Unavailable":Number(det.anomaly_count).toLocaleString(),det.results_available?"Saved detector results":"No hybrid artifact")}${metric("Latest temperature",latest.tempr==null?"—":Number(latest.tempr).toFixed(2),latest.obstime||"")}${metric("Latest pressure",latest.ap==null?"—":Number(latest.ap).toFixed(2),"Source unit unknown")}${metric("Latest wind speed",latest.ws==null?"—":Number(latest.ws).toFixed(2),"Source unit unknown")}${metric("Latest wind direction",latest.wd==null?"—":Number(latest.wd).toFixed(2),"Circular angle; verify source unit")}${metric("Latest humidity",latest.rh==null?"—":Number(latest.rh).toFixed(2),"Source value; unit unverified")}${metric("Mean heuristic health",healthAverage,"Not a failure probability")}</section>
    <section class="content-section"><div class="section-heading"><div><p class="eyebrow">SENSOR TELEMETRY</p><h2>Recent observations</h2></div><span class="section-note">Latest 500 rows · raw source values</span></div><div class="chart-grid">${Object.entries(sensors).map(([k,l])=>`<article class="panel chart-panel"><div class="panel-heading"><div><h3>${l}</h3><p>${k==="rh"?"Source unit unverified":"Source unit not documented"}</p></div></div><div class="chart-area" id="overview-${k}"></div></article>`).join("")}</div></section>
    <section class="panel"><div class="panel-heading"><div><h3>Latest sensor health</h3><p>Transparent heuristic from rule flags, not failure probabilities</p></div></div>${table(health,[{key:"sensor",label:"Sensor"},{key:"health_score",label:"Score"},{key:"status",label:"Status"},{key:"persistent_flag_count",label:"Flagged observations (last 24)"}])}</section>
    <section class="panel"><h3>Recent anomaly alerts</h3>${table(alerts.records,[{key:"obstime",label:"Timestamp"},{key:"detector_agreement_count",label:"Agreement"},{key:"hybrid_severity",label:"Review severity"},{key:"evidence_sources",label:"Evidence"}])}</section>`;
  for(const k of Object.keys(sensors)) chart(`overview-${k}`,d.chart_data,"obstime",k,k==="wd"?"Wind direction (degrees)":sensors[k],colors[k]);
}
async function renderDataset() {
  const qs=new URLSearchParams({page:datasetPage,page_size:30});
  for(const [key,id] of [["q","datasetQuery"],["start","datasetStartFilter"],["end","datasetEndFilter"]]){const old=document.getElementById(id);if(old?.value)qs.set(key,old.value);}
  const [summary, data]=await Promise.all([api("/api/dataset/summary"),api(`/api/dataset/records?${qs}`)]);
  $("#pageContent").innerHTML=`<div class="panel"><div class="section-heading"><div><p class="eyebrow">SOURCE CSV</p><h2>${Number(summary.rows).toLocaleString()} observations</h2></div><span class="section-note">${esc(summary.humidity_note)}</span></div><div class="table-wrap"><table><thead><tr><th>Column</th><th>Type</th><th>Description</th></tr></thead><tbody>${summary.columns.map(c=>`<tr><td>${esc(c.name)}</td><td>${esc(c.dtype)}</td><td>${esc(c.description)}</td></tr>`).join("")}</tbody></table></div><h3>Descriptive statistics</h3>${table(summary.statistics,Object.keys(summary.statistics[0]||{}).map(k=>({key:k,label:k})))}<h3>Correlation (raw columns)</h3><div id="correlationChart" class="chart-area"></div></div>
    <section class="panel"><h3>Sensor distributions</h3><div class="chart-grid">${Object.entries(sensors).map(([k,v])=>`<article class="panel"><p>${v}</p><div class="chart-area" id="distribution-${k}"></div></article>`).join("")}</div></section>
    <section class="panel"><div class="section-heading"><div><p class="eyebrow">RECORDS</p><h2>Dataset explorer</h2></div><input id="datasetQuery" class="input" placeholder="Search records" value="${esc($("#datasetQuery")?.value||"")}"><label>From <input id="datasetStartFilter" class="input" type="date" value="${esc($("#datasetStartFilter")?.value||"")}"></label><label>To <input id="datasetEndFilter" class="input" type="date" value="${esc($("#datasetEndFilter")?.value||"")}"></label><button class="button" id="searchRecords">Apply filters</button></div>${table(data.records,Object.keys(data.records[0]||{}).map(k=>({key:k,label:k})))}<div class="pagination"><span>${data.total.toLocaleString()} matching records · page ${data.page}</span><button class="button" id="previousPage" ${datasetPage<=1?"disabled":""}>Previous</button><button class="button" id="nextPage" ${datasetPage*data.page_size>=data.total?"disabled":""}>Next</button></div></section>`;
  const corr=summary.correlation, el=document.getElementById("correlationChart");
  if(window.Plotly) Plotly.react(el,[{z:corr.values,x:corr.sensors,y:corr.sensors,type:"heatmap",colorscale:"Viridis",zmin:-1,zmax:1}],{margin:{l:100,r:20,t:10,b:50},paper_bgcolor:"rgba(0,0,0,0)",font:{color:"#91a2b9"}},{responsive:true,displayModeBar:false}); else el.textContent="Chart library unavailable.";
  for(const [sensor,bins] of Object.entries(summary.distributions||{})){if(window.Plotly)Plotly.react(document.getElementById(`distribution-${sensor}`),[{x:bins.map(x=>x.center),y:bins.map(x=>x.count),type:"bar",marker:{color:colors[sensor]}}],{margin:{l:38,r:8,t:5,b:35},paper_bgcolor:"rgba(0,0,0,0)",plot_bgcolor:"rgba(0,0,0,0)",font:{color:"#91a2b9"},xaxis:{title:"Source value",gridcolor:"#24344b"},yaxis:{title:"Rows",gridcolor:"#24344b"}},{responsive:true,displayModeBar:false})}
  $("#searchRecords").onclick=()=>{datasetPage=1;renderDataset().catch(showError)};
  $("#previousPage").onclick=()=>{datasetPage--;renderDataset().catch(showError)};
  $("#nextPage").onclick=()=>{datasetPage++;renderDataset().catch(showError)};
}
async function renderQuality() {
  const d=await api("/api/data-quality");
  $("#pageContent").innerHTML=`<section class="metric-grid">${metric("Flagged rows",d.flagged_count,"Screening flags; review context")}${metric("Duplicate timestamps",d.duplicate_timestamps,"Repeated timestamp values")}${metric("Timestamp gaps",d.timestamp_gaps.length,"Gaps larger than inferred interval")}${metric("Missing cells",d.missing_by_column.reduce((a,x)=>a+x.count,0),"By source column")}</section><div class="panel"><h2>Quality summary</h2><div id="qualityChart" class="chart-area"></div><h2>Missing values</h2>${table(d.missing_by_column,[{key:"column",label:"Column"},{key:"count",label:"Missing"}])}<h2>Quality checks</h2>${table(d.summary,[{key:"metric",label:"Check"},{key:"value",label:"Result"}])}<h2>Timestamp gaps</h2>${table(d.timestamp_gaps,[{key:"obstime",label:"Next timestamp"},{key:"gap",label:"Gap"}])}<h2>Flagged records (first 300)</h2>${table(d.flagged_records,Object.keys(d.flagged_records[0]||{}).slice(0,10).map(k=>({key:k,label:k})))}</div>`;
  const bars=[...d.missing_by_column.map(x=>({label:`Missing ${x.column}`,value:x.count})),{label:"Duplicate timestamps",value:d.duplicate_timestamps},{label:"Timestamp gaps",value:d.timestamp_gaps.length},{label:"Flagged rows",value:d.flagged_count}];if(window.Plotly)Plotly.react($("#qualityChart"),[{x:bars.map(x=>x.label),y:bars.map(x=>x.value),type:"bar",marker:{color:"#d7ad72"}}],{margin:{l:40,r:10,t:10,b:95},paper_bgcolor:"rgba(0,0,0,0)",plot_bgcolor:"rgba(0,0,0,0)",font:{color:"#91a2b9"},xaxis:{tickangle:-35,gridcolor:"#24344b"},yaxis:{gridcolor:"#24344b"}},{responsive:true,displayModeBar:false});
}
async function renderPreprocessing() {
  const d=await api("/api/preprocessing");
  $("#pageContent").innerHTML=`<section class="metric-grid">${Object.entries(d.split_rows).map(([k,v])=>metric(`${k} observations`,v==null?"Unavailable":Number(v).toLocaleString(),"Chronological partition")).join("")}</section><article class="panel"><p class="eyebrow">PIPELINE SUMMARY</p><h2>Training and inference preparation</h2><p>${esc(d.method)}</p><p><b>Scaler artifact:</b> ${d.scaler_available?"Available":"Unavailable"}</p><p><b>Missing-value handling:</b> ${esc(d.missing_handling)}</p><p><b>Feature schema:</b> ${esc(d.features.join(", "))}</p><p>Scaling artifacts are fitted on the training partition by the analysis pipeline. Incomplete rows remain available in the source explorer and quality view.</p><h3>Raw versus processed sample</h3><select class="input" id="processedSensor">${["tempr","ap","ws","rh"].map(k=>`<option value="${k}">${sensors[k]}</option>`).join("")}</select><div class="chart-grid"><div><p>Raw source readings</p><div id="rawChart" class="chart-area"></div></div><div><p>Training-scaled readings</p><div id="scaledChart" class="chart-area"></div></div></div><h3>Scaler training parameters</h3>${table(d.scaler_stats,Object.keys(d.scaler_stats[0]||{}).map(k=>({key:k,label:k})))}</article>`;
  const draw=()=>{const sensor=$("#processedSensor").value;chart("rawChart",d.sample,"obstime",sensor,sensors[sensor],colors[sensor]);chart("scaledChart",d.sample,"obstime",`${sensor}_scaled`,`${sensors[sensor]} · scaled`,"#e6b86b")};$("#processedSensor").onchange=draw;draw();
}
async function renderTimeSeries() {
  $("#pageContent").innerHTML=`<section class="panel"><div class="section-heading"><div><p class="eyebrow">TEMPORAL ANALYSIS</p><h2>Sensor behaviour</h2></div><select class="input" id="sensorSelect">${Object.entries(sensors).map(([k,v])=>`<option value="${k}">${v}</option>`).join("")}</select><label>From <input id="seriesStart" class="input" type="date"></label><label>To <input id="seriesEnd" class="input" type="date"></label><button class="button" id="seriesApply">Apply</button><button class="button" id="seriesReset" type="button">Show all dates</button></div><div id="seriesMessage" class="section-note"></div><div id="timeChart" class="chart-area chart-large"></div><div id="timeStats"></div><div class="chart-grid"><article class="panel"><h3 id="acfTitle">ACF</h3><div id="acfChart" class="chart-area"></div></article><article class="panel"><h3 id="pacfTitle">PACF</h3><div id="pacfChart" class="chart-area"></div></article><article class="panel"><h3>Average by hour</h3><div id="hourChart" class="chart-area"></div></article><article class="panel"><h3>Average by month</h3><div id="monthChart" class="chart-area"></div></article></div><div id="stationarity"></div></section>`;
  // Browsers may restore an old, out-of-range date selection after navigation.
  // Start with the complete historical dataset so the analysis is populated.
  $("#seriesStart").value="";
  $("#seriesEnd").value="";
  const load=async(ignoreRestoredDates=false)=>{
    const sensorValue=$("#sensorSelect").value;
    const normalizeDate=value=>{const match=/^(\d{2})[-/](\d{2})[-/](\d{4})$/.exec(value||"");return match?`${match[3]}-${match[2]}-${match[1]}`:value;};
    const startValue=normalizeDate($("#seriesStart").value);
    const endValue=normalizeDate($("#seriesEnd").value);
    const request=async(includeDates=true)=>{const params=new URLSearchParams({sensor:sensorValue});const start=normalizeDate($("#seriesStart").value),end=normalizeDate($("#seriesEnd").value);if(includeDates&&start)params.set("start",start);if(includeDates&&end)params.set("end",end);return api(`/api/time-series?${params}`);};
    const resolveRange=async response=>{
      let available=response.available_range||{};
      if(!available.start||!available.end){try{const summary=await api("/api/dashboard");available={start:String(summary.dataset?.start_time||"").slice(0,10),end:String(summary.dataset?.end_time||"").slice(0,10)};}catch(_error){available={};}}
      return available;
    };
    let d;
    let range={};
    let dateMessage="";
    if(ignoreRestoredDates){
      d=await request(false);
      range=await resolveRange(d);
      $("#seriesStart").value="";
      $("#seriesEnd").value="";
      dateMessage="Date filters were cleared on entry so the full dataset is shown. Set a range and press Apply to filter.";
    } else if(startValue&&endValue&&startValue>endValue){
      d=await request(false);
      range=await resolveRange(d);
      $("#seriesStart").value=range.start||"";
      $("#seriesEnd").value=range.end||"";
      dateMessage="The selected start date was after the end date. Showing the full available dataset.";
      d=await request();
    } else {
      d=await request();
      range=await resolveRange(d);
      const outside=(startValue&&range.end&&startValue>range.end)||(endValue&&range.start&&endValue<range.start);
      if(outside&&range.start&&range.end){
        $("#seriesStart").value=range.start;
        $("#seriesEnd").value=range.end;
        dateMessage=`The selected dates are outside the data range (${range.start} to ${range.end}). Showing the full available dataset.`;
        d=await request();
      }
    }
    // A stale server, browser-restored value, or date parser mismatch can
    // still produce an empty filtered response. Retry unfiltered so the page
    // never silently renders a blank chart when source readings exist.
    if(!Array.isArray(d.records)||d.records.length===0){
      d=await request(false);
      range=await resolveRange(d);
      $("#seriesStart").value="";
      $("#seriesEnd").value="";
      dateMessage="The selected dates returned no rows. Showing all available measurements instead.";
    }
    const sensor=sensors[d.sensor]?d.sensor:$("#sensorSelect").value;
    const records=Array.isArray(d.records)?d.records:[];
    const statistics=Array.isArray(d.statistics)?d.statistics:[];
    const acf=Array.isArray(d.acf)?d.acf:[];
    const pacf=Array.isArray(d.pacf)?d.pacf:[];
    const profiles=d.seasonal_profiles&&typeof d.seasonal_profiles==="object"?d.seasonal_profiles:{};
    const hourRows=Array.isArray(profiles.hour)?profiles.hour:[];
    const monthRows=Array.isArray(profiles.month)?profiles.month:[];
    range=d.available_range?.start?d.available_range:range;
    if(d.filter_message){
      dateMessage=d.filter_message;
      if(range.start)$("#seriesStart").value=range.start;
      if(range.end)$("#seriesEnd").value=range.end;
    }
    const shownCount=d.filtered_count??(records.length?`${records.length} recent chart` : 0);
    if(sensor==="wd"){
      const rangeText=d.selected_range?.start
        ? `selected valid directions ${d.selected_range.start} to ${d.selected_range.end}; available ${range.start||"unknown"} to ${range.end||"unknown"}`
        : `no valid directions in selected date range; available ${range.start||"unknown"} to ${range.end||"unknown"}`;
      $("#seriesMessage").textContent=`${dateMessage?dateMessage+" ":""}Showing ${typeof shownCount==="number"?shownCount.toLocaleString():shownCount} observations | ${rangeText}.`;
    } else {
      $("#seriesMessage").textContent=`${dateMessage?dateMessage+" ":""}Showing ${typeof shownCount==="number"?shownCount.toLocaleString():shownCount} observations · available data ${range.start||"unknown"} to ${range.end||"unknown"}.`;
    }
    $("#seriesReset").onclick=()=>{ $("#seriesStart").value=""; $("#seriesEnd").value=""; load(true).catch(showError); };
    const averageKey="rolling_mean";
    const rollingTrace=sensor==="wd"
      ? windDirectionTrace(records,averageKey,"24 row circular rolling mean","#e6b86b",1)
      : {x:records.map(r=>r.obstime),y:records.map(r=>r[averageKey]),type:"scatter",mode:"lines",name:"24 row rolling mean",line:{color:"#e6b86b",width:1}};
    chart("timeChart",records,"obstime",sensor,sensor==="wd"?"Wind direction (degrees)":(d.label||sensors[sensor]),colors[sensor],[rollingTrace]);
    $("#timeStats").innerHTML=`<p>${esc(d.unit_note||"Source units are not documented.")}</p>${table(statistics,Object.keys(statistics[0]||{}).map(k=>({key:k,label:k})))}`;
    const plotLag=(id,values,name)=>{const el=$("#"+id);if(!window.Plotly||!el)return;if(!values.length){el.innerHTML='<div class="chart-empty">Not enough readings for this analysis.</div>';return;}Plotly.react(el,[{x:values.map((_,i)=>i),y:values,type:"bar",name}],{margin:{l:40,r:8,t:5,b:35},paper_bgcolor:"rgba(0,0,0,0)",plot_bgcolor:"rgba(0,0,0,0)",font:{color:"#91a2b9"},xaxis:{title:"Lag",gridcolor:"#24344b"},yaxis:{gridcolor:"#24344b"}},{responsive:true,displayModeBar:false});};
    const plotLagComponents=(id,components)=>{const el=$("#"+id);if(!window.Plotly||!el)return;const traces=Object.entries(components||{}).filter(([,values])=>values.length).map(([component,values])=>({x:values.map((_,i)=>i),y:values,type:"bar",name:component==="sine"?"sin(wd)":"cos(wd)"}));if(!traces.length){el.innerHTML='<div class="chart-empty">Not enough valid wind directions for this analysis.</div>';return;}Plotly.react(el,traces,{margin:{l:40,r:8,t:5,b:35},paper_bgcolor:"rgba(0,0,0,0)",plot_bgcolor:"rgba(0,0,0,0)",font:{color:"#91a2b9"},barmode:"group",xaxis:{title:"Lag",gridcolor:"#24344b"},yaxis:{range:[-1,1],gridcolor:"#24344b"}},{responsive:true,displayModeBar:false});};
    $("#acfTitle").textContent=sensor==="wd"?"ACF · sine/cosine":"ACF";
    $("#pacfTitle").textContent=sensor==="wd"?"PACF · sine/cosine":"PACF";
    if(sensor==="wd"){
      plotLagComponents("acfChart",d.acf_components);
      plotLagComponents("pacfChart",d.pacf_components);
    } else {
      plotLag("acfChart",acf,"ACF");plotLag("pacfChart",pacf,"PACF");
    }
    const seasonalPlot=(id,rows,x)=>{const el=$("#"+id);if(!el||!window.Plotly)return;if(!rows.length){el.innerHTML='<div class="chart-empty">No seasonal profile available.</div>';return;}const trace=sensor==="wd"?windDirectionTrace(rows,sensor,sensors[sensor],colors[sensor],1.6,x):{x:rows.map(r=>r[x]),y:rows.map(r=>r[sensor]),type:"scatter",mode:"lines+markers",line:{color:colors[sensor]}};Plotly.react(el,[trace],{margin:{l:42,r:10,t:8,b:38},paper_bgcolor:"rgba(0,0,0,0)",plot_bgcolor:"rgba(0,0,0,0)",font:{color:"#91a2b9"},xaxis:{gridcolor:"#24344b"},yaxis:sensor==="wd"?{range:[0,360],tickvals:[0,90,180,270,360],gridcolor:"#24344b"}:{gridcolor:"#24344b"}},{responsive:true,displayModeBar:false});};
    seasonalPlot("hourChart",hourRows,"hour");seasonalPlot("monthChart",monthRows,"month");
    const stationarity=d.stationarity&&typeof d.stationarity==="object"?Object.entries(d.stationarity).map(([metric,value])=>({metric,value})):[];
    $("#stationarity").innerHTML=`<h3>${sensor==="wd"?"Stationarity checks on all selected valid sine/cosine observations":"Stationarity checks (last up to 1,200 valid values)"}</h3><p>ADF null: unit root. KPSS null: level stationary.${sensor==="wd"?" Tests run separately on sin(wd) and cos(wd).":" Interpret the paired results with care."}</p>${table(stationarity,[{key:"metric",label:"Test"},{key:"value",label:"Result"}])}`;
  };
  $("#sensorSelect").onchange=()=>load().catch(showError);$("#seriesApply").onclick=()=>load().catch(showError); await load(true);
}
async function renderAnomalies() {
  $("#pageContent").innerHTML=`<section class="panel"><div class="section-heading"><div><p class="eyebrow">MODEL OUTPUT</p><h2>Detector review</h2></div><label>Detector<select class="input" id="detectorSelect"><option value="rule">Rule-based</option><option value="isolation">Isolation Forest</option><option value="autoencoder">Autoencoder</option><option value="hybrid" selected>Hybrid</option></select></label><label>Sensor trend<select class="input" id="anomalySensor">${Object.entries(sensors).map(([k,v])=>`<option value="${k}">${v}</option>`).join("")}</select></label></div><div class="metric-grid" id="detectorSummary"></div><div id="sensorBreakdown"></div><div id="anomalyChart" class="chart-area chart-large"></div><div id="anomalyTable"></div></section>`;
  const load=async()=>{const detector=$("#detectorSelect").value;const [d,dash]=await Promise.all([api(`/api/anomalies?limit=200&detector=${detector}`),api("/api/dashboard")]);anomalyRows=d.records||[];const rows=anomalyRows;const latest=rows.slice(-1)[0];$("#detectorSummary").innerHTML=metric("Flagged observations",d.available?Number(d.count).toLocaleString():"Unavailable",`${detector} outputs`)+metric("Score threshold",d.threshold==null?"Not available":Number(d.threshold).toPrecision(5),"Validation-set cutoff where applicable")+metric("Latest flag",latest?.obstime||"—",d.message);$("#sensorBreakdown").innerHTML=d.sensor_counts?table(Object.entries(d.sensor_counts).map(([sensor,count])=>({sensor:sensors[sensor],count})),[{key:"sensor",label:"Sensor"},{key:"count",label:"Rule evidence rows"}]):`<p class="muted">${esc(d.sensor_note||"Sensor attribution is unavailable.")}</p>`;const sensor=$("#anomalySensor").value;const plotKey=sensor;const key=rows.map(r=>r.obstime).filter(Boolean);const flagged=new Set(key);const base=dash.chart_data||[];const trace={x:base.filter(r=>flagged.has(r.obstime)).map(r=>r.obstime),y:base.filter(r=>flagged.has(r.obstime)).map(r=>r[plotKey]),type:"scatter",mode:"markers",name:"Detector flagged row",marker:{color:"#e17d82",size:7}};chart("anomalyChart",base,"obstime",plotKey,sensor==="wd"?"Wind direction (degrees)":sensors[sensor],colors[sensor],[trace]);$("#anomalyTable").innerHTML=table(rows,[{key:"obstime",label:"Timestamp"},{key:"tempr",label:"Temperature"},{key:"ap",label:"Pressure"},{key:"ws",label:"Wind speed"},{key:"wd",label:"Wind direction"},{key:"rh",label:"Humidity source value"},{key:"rule_based_anomaly",label:"Rules"},{key:"isolation_anomaly",label:"Isolation Forest"},{key:"isolation_anomaly_score",label:"IF score"},{key:"autoencoder_anomaly",label:"Autoencoder"},{key:"reconstruction_error",label:"AE error"},{key:"detector_agreement_count",label:"Agreement"},{key:"hybrid_severity",label:"Severity"}]);};
  $("#detectorSelect").onchange=()=>load().catch(showError);$("#anomalySensor").onchange=()=>load().catch(showError);await load();
}
async function renderHybrid() {
 const d=await api("/api/hybrid?limit=250"); const rows=d.records||[];
 $("#pageContent").innerHTML=`<section class="status-banner"><div class="status-banner-icon">2/3</div><div><strong>Hybrid detector evidence</strong><p>Missing model outputs remain missing. Historical scores are saved outputs and are not failure diagnoses.</p></div></section><section class="panel"><h2>Detector votes over time</h2><div id="hybridChart" class="chart-area chart-large"></div><h2>Detector votes and hybrid history</h2>${table(rows,[{key:"obstime",label:"Timestamp"},{key:"rule_based_anomaly",label:"Rule"},{key:"isolation_anomaly",label:"Isolation Forest"},{key:"autoencoder_anomaly",label:"Autoencoder"},{key:"available_detector_count",label:"Available"},{key:"detector_agreement_count",label:"Votes"},{key:"hybrid_anomaly",label:"Hybrid flag"},{key:"hybrid_severity",label:"Severity"},{key:"evidence_sources",label:"Evidence"}])}</section>`;
 if(window.Plotly)Plotly.react($("#hybridChart"),[{x:rows.map(r=>r.obstime),y:rows.map(r=>r.detector_agreement_count),type:"scatter",mode:"lines+markers",name:"Detector votes",line:{color:"#61b7a8"},marker:{color:rows.map(r=>r.hybrid_anomaly?"#e17d82":"#61b7a8"),size:rows.map(r=>r.hybrid_anomaly?7:4)}}],{margin:{l:45,r:12,t:8,b:40},paper_bgcolor:"rgba(0,0,0,0)",plot_bgcolor:"rgba(0,0,0,0)",font:{color:"#91a2b9"},xaxis:{type:"date",gridcolor:"#24344b"},yaxis:{title:"Agreement count",gridcolor:"#24344b",dtick:1}},{responsive:true,displayModeBar:false});
}
async function renderHealth() {
 const d=await api("/api/sensor-health");
 $("#pageContent").innerHTML=`<section class="status-banner"><div class="status-banner-icon">i</div><div><strong>Heuristic monitoring score</strong><p>${esc(d.interpretation)}</p></div></section><section class="panel"><h2>Health trend</h2><div class="chart-area chart-large" id="healthChart"></div><h2>Frozen, drift, missing and persistent indicators</h2><label for="indicatorSensor">Sensor</label><select class="input" id="indicatorSensor">${Object.entries(sensors).map(([key,label])=>`<option value="${key}">${label}</option>`).join("")}</select><div class="chart-area chart-large" id="indicatorChart"></div><h2>Latest sensor states</h2>${table(d.latest,[{key:"sensor",label:"Sensor"},{key:"health_score",label:"Score"},{key:"status",label:"Status"},{key:"issue_count",label:"Recent flags"},{key:"frozen_warning",label:"Frozen warning"},{key:"frozen_count",label:"Frozen rows"},{key:"drift_indicator",label:"Drift indicator"},{key:"drift_count",label:"Drift rows"},{key:"missing_count",label:"Missing rows"},{key:"persistent_warning",label:"Persistent warning"}])}</section>`;
 const hist=d.history||[];
 const drawHealth=()=>{const dashes=["solid","dash","dot","dashdot","longdash"];const traces=Object.keys(sensors).map((sensor,i)=>({x:hist.map(r=>r.obstime),y:hist.map(r=>r[`${sensor}_health_score`]),type:"scatter",mode:"lines",name:sensors[sensor],line:{color:colors[sensor],width:1.6,dash:dashes[i]},connectgaps:false,hovertemplate:"%{x|%Y-%m-%d %H:%M}<br>Health score: %{y:.2f}/100<extra>%{fullData.name}</extra>"}));if(window.Plotly){const latest=new Date(hist[hist.length-1].obstime);const start=new Date(latest);start.setMonth(start.getMonth()-6);const pad=n=>String(n).padStart(2,"0");const localDate=d=>`${d.getFullYear()}-${pad(d.getMonth()+1)}-${pad(d.getDate())}T${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;Plotly.react($("#healthChart"),traces,{margin:{l:55,r:15,t:82,b:105},paper_bgcolor:"rgba(0,0,0,0)",plot_bgcolor:"rgba(0,0,0,0)",font:{color:"#91a2b9"},yaxis:{title:"Health score",range:[0,100],dtick:10,gridcolor:"#24344b"},xaxis:{type:"date",range:[localDate(start),localDate(latest)],gridcolor:"#24344b",rangeselector:{x:0,y:1.2,xanchor:"left",yanchor:"bottom",bgcolor:"#17263b",activecolor:"#263c59",bordercolor:"#31445f",borderwidth:1,font:{color:"#b9c8de",size:11},buttons:[{count:1,label:"1m",step:"month",stepmode:"backward"},{count:3,label:"3m",step:"month",stepmode:"backward"},{count:6,label:"6m",step:"month",stepmode:"backward"},{count:1,label:"1y",step:"year",stepmode:"backward"}]},rangeslider:{visible:true,thickness:0.12}},legend:{orientation:"h",x:1,y:1.2,xanchor:"right",yanchor:"bottom",font:{color:"#91a2b9",size:10}},hovermode:"x unified"},{responsive:true,displayModeBar:false});}else $("#healthChart").textContent="Chart library unavailable.";};
 const drawIndicators=()=>{const sensor=$("#indicatorSensor").value;const names=["frozen_count","drift_count","missing_count","persistent_flag_count"];const labels=["Frozen","Drift","Missing","Persistent"];const indicators=names.map((suffix,i)=>({x:hist.map(r=>r.obstime),y:hist.map(r=>r[`${sensor}_${suffix}`]),type:"scatter",mode:"lines",name:labels[i],line:{color:["#86a9e8","#e6a23c","#61b7a8","#e17d82"][i],width:1.7},connectgaps:false,hovertemplate:"%{x|%Y-%m-%d %H:%M}<br>"+labels[i]+": %{y}<extra></extra>"}));if(window.Plotly)Plotly.react($("#indicatorChart"),indicators,{margin:{l:55,r:15,t:10,b:40},paper_bgcolor:"rgba(0,0,0,0)",plot_bgcolor:"rgba(0,0,0,0)",font:{color:"#91a2b9"},yaxis:{title:"Rows in recent 24 observations",rangemode:"tozero",dtick:2,gridcolor:"#24344b"},xaxis:{type:"date",gridcolor:"#24344b"},legend:{orientation:"h",y:-0.25}},{responsive:true,displayModeBar:false});};
 $("#indicatorSensor").onchange=drawIndicators;drawHealth();drawIndicators();
}
async function renderExplain() {
 const d=await api("/api/anomalies?limit=500"); anomalyRows=d.records||[];
 $("#pageContent").innerHTML=`<section class="panel"><p class="eyebrow">OBSERVATION REVIEW</p><h2>Evidence details</h2>${anomalyRows.length?`<label for="anomalySelect">Flagged timestamp</label><select class="input" id="anomalySelect">${anomalyRows.map((r,i)=>`<option value="${i}">${esc(r.obstime)} · ${esc(r.hybrid_severity||"flagged")}</option>`).join("")}</select><div class="detail-grid" id="explanation"></div>`:`<div class="empty-state">${esc(d.message||"No flagged observations available.")}</div>`}</section>`;
 const display=()=>{const r=anomalyRows[Number($("#anomalySelect").value)];const keys=["obstime",...Object.keys(sensors),"rule_based_anomaly","isolation_anomaly","autoencoder_anomaly","detector_agreement_count","hybrid_severity","evidence_status","rule_flag_count","isolation_anomaly_score","reconstruction_error","evidence_sources"];const activeRuleFlags=Object.keys(r).filter(k=>(k.startsWith("rule_")||k.startsWith("flag_")||k.startsWith("quality_"))&&! ["rule_anomaly","rule_based_anomaly","rule_flag_count","rule_severity"].includes(k)&&[true,1,"1","true"].includes(typeof r[k]==="string"?r[k].toLowerCase():r[k]));const contributions=Object.keys(r).filter(k=>k.endsWith("_reconstruction_error")&&k!=="reconstruction_error"&&Number.isFinite(Number(r[k]))).sort((a,b)=>Number(r[b])-Number(r[a])).slice(0,5);$("#explanation").innerHTML=keys.filter(k=>r[k]!==undefined).map(k=>`<div class="detail-item"><span>${esc(sensors[k]||k)}</span><b>${esc(r[k])}</b></div>`).join("")+`<div class="detail-item"><span>Supporting stored flags</span><b>${activeRuleFlags.length?activeRuleFlags.map(esc).join(", "):"No stored per-sensor flag"}</b></div><div class="detail-item"><span>Largest AE feature contributions</span><b>${contributions.length?contributions.map(k=>`${esc(k.replace("_reconstruction_error",""))}: ${Number(r[k]).toPrecision(4)}`).join(" · "):"Unavailable"}</b></div><p class="muted">Autoencoder contributions show squared reconstruction errors in scaled feature space; they are descriptive evidence, not causal explanations. Statistical flags do not confirm a sensor failure.</p>`;};
 if(anomalyRows.length){$("#anomalySelect").onchange=display;display();}
}
function renderReports(){ $("#pageContent").innerHTML=`<section class="panel"><p class="eyebrow">DOWNLOADS</p><h2>Export project data</h2><p>Downloads are generated from the source dataset and current analysis outputs.</p><div class="export-grid">${[["dataset","Dataset records"],["anomalies","Anomaly records"],["health","Sensor health report"],["quality","Data quality report"],["analysis","Consolidated analysis report"]].map(([id,label])=>`<a class="export-card" href="/api/reports/export/${id}"><b>${label}</b><span>Download CSV ↗</span></a>`).join("")}</div></section>`; }
function showError(err){$("#pageContent").innerHTML=`<div class="error-box">${esc(err.message||"Could not load this page.")}</div>`;$("#connectionState").textContent="Data unavailable";$("#connectionState").className="connection-state error";}
async function render() {
 nav(); const page=pages.find(p=>p[0]===current); $("#pageTitle").textContent=page?.[1]||"Overview";
 $("#connectionState").textContent="Loading";$("#connectionState").className="connection-state";
 try {
  if(current==="overview")await renderOverview(await api("/api/dashboard"));
  else if(current==="dataset")await renderDataset(); else if(current==="quality")await renderQuality();
  else if(current==="preprocessing")await renderPreprocessing(); else if(current==="timeseries")await renderTimeSeries();
  else if(current==="anomalies")await renderAnomalies(); else if(current==="hybrid")await renderHybrid();
  else if(current==="health")await renderHealth(); else if(current==="explainability")await renderExplain();
  else renderReports();
  $("#connectionState").textContent="Backend connected";$("#connectionState").className="connection-state connected";
 } catch(e){showError(e);}
}
window.addEventListener("hashchange",()=>{current=location.hash.slice(1)||"overview";render();});
document.addEventListener("DOMContentLoaded",()=>{$("#refreshButton").onclick=()=>render();current=location.hash.slice(1)||"overview";render();});
