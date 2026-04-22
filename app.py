"""
Flask web application for the Course Recommender System.
Run:  python app.py
Then open  http://localhost:5000
"""

from flask import Flask, request, jsonify, render_template_string
import os, json
from recommender import CourseRecommender

app = Flask(__name__)

# ── Load recommender once at startup ────────────────────────────────────────
CSV_PATH = os.environ.get("COURSERA_CSV", "coursera_data.csv")

try:
    REC = CourseRecommender(CSV_PATH)
    difficulties  = REC.get_unique_values("course_difficulty")
    cert_types    = REC.get_unique_values("course_certificate_type")
    organizations = REC.get_unique_values("course_organization")
    LOAD_ERROR = None
except Exception as e:
    REC = None
    difficulties = cert_types = organizations = []
    LOAD_ERROR = str(e)

# ── HTML template (single-file app) ─────────────────────────────────────────
HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>CourseCompass — Hybrid Recommender</title>
<link href="https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Mono:ital,wght@0,300;0,400;1,300&display=swap" rel="stylesheet">
<style>
:root {
  --bg:       #0b0e14;
  --surface:  #13181f;
  --border:   #1e2633;
  --accent:   #5bffc4;
  --accent2:  #ffb86a;
  --text:     #d4dce8;
  --muted:    #5b6878;
  --danger:   #ff6b6b;
  --good:     #5bffc4;
  --warn:     #ffb86a;
}
*{box-sizing:border-box;margin:0;padding:0;}
body{background:var(--bg);color:var(--text);font-family:'DM Mono',monospace;min-height:100vh;}

/* ── Header ── */
header{padding:2.5rem 3rem 1.5rem;border-bottom:1px solid var(--border);display:flex;align-items:baseline;gap:1.5rem;}
header h1{font-family:'Syne',sans-serif;font-size:2rem;font-weight:800;letter-spacing:-.02em;color:#fff;}
header h1 span{color:var(--accent);}
header p{font-size:.75rem;color:var(--muted);letter-spacing:.1em;text-transform:uppercase;}

/* ── Layout ── */
main{display:grid;grid-template-columns:320px 1fr;min-height:calc(100vh - 90px);}
aside{background:var(--surface);border-right:1px solid var(--border);padding:2rem 1.5rem;display:flex;flex-direction:column;gap:1.4rem;}
section#results{padding:2rem 2.5rem;}

/* ── Form ── */
label{font-size:.68rem;letter-spacing:.12em;text-transform:uppercase;color:var(--muted);display:block;margin-bottom:.4rem;}
input,select,textarea{
  width:100%;background:#0b0e14;border:1px solid var(--border);color:var(--text);
  font-family:'DM Mono',monospace;font-size:.82rem;padding:.55rem .75rem;
  border-radius:4px;outline:none;transition:border-color .15s;
}
input:focus,select:focus,textarea:focus{border-color:var(--accent);}
textarea{resize:vertical;min-height:80px;}
select option{background:#13181f;}

.row{display:grid;grid-template-columns:1fr 1fr;gap:.75rem;}
.range-row{display:flex;justify-content:space-between;align-items:center;}
input[type=range]{flex:1;accent-color:var(--accent);}
.range-val{font-size:.75rem;color:var(--accent);min-width:24px;text-align:right;}

button#go{
  width:100%;padding:.7rem;background:var(--accent);color:#000;font-family:'Syne',sans-serif;
  font-weight:700;font-size:.9rem;letter-spacing:.05em;border:none;border-radius:4px;cursor:pointer;
  transition:opacity .15s;
}
button#go:hover{opacity:.85;}
button#go:disabled{opacity:.4;cursor:not-allowed;}

/* ── Results ── */
#results-header{display:flex;justify-content:space-between;align-items:baseline;margin-bottom:1.5rem;}
#results-header h2{font-family:'Syne',sans-serif;font-size:1.1rem;font-weight:700;}
#results-header span{font-size:.72rem;color:var(--muted);}

.card{
  background:var(--surface);border:1px solid var(--border);border-radius:6px;
  padding:1.25rem 1.5rem;margin-bottom:1rem;position:relative;
  transition:border-color .15s;
}
.card:hover{border-color:#2e3d52;}
.card-rank{
  position:absolute;top:1.1rem;right:1.25rem;font-family:'Syne',sans-serif;
  font-size:1.8rem;font-weight:800;color:var(--border);letter-spacing:-.04em;
}
.card-title{font-family:'Syne',sans-serif;font-size:1rem;font-weight:700;color:#fff;margin-bottom:.3rem;padding-right:3rem;}
.card-org{font-size:.72rem;color:var(--muted);margin-bottom:.75rem;letter-spacing:.05em;}

.pills{display:flex;flex-wrap:wrap;gap:.35rem;margin-bottom:.85rem;}
.pill{font-size:.65rem;padding:.2rem .55rem;border-radius:2px;letter-spacing:.06em;text-transform:uppercase;font-family:'DM Mono',monospace;}
.pill-diff{background:#1a2235;color:#6ea4d6;}
.pill-cert{background:#1a2030;color:#8e7dbd;}
.pill-skill{background:#161e1a;color:#6db99a;}

.scores{display:grid;grid-template-columns:repeat(3,1fr);gap:.5rem;margin-bottom:.75rem;}
.score-box{background:#0b0e14;border:1px solid var(--border);border-radius:3px;padding:.4rem .6rem;text-align:center;}
.score-box .val{font-size:1rem;font-weight:700;font-family:'Syne',sans-serif;}
.score-box .lbl{font-size:.6rem;color:var(--muted);letter-spacing:.08em;text-transform:uppercase;margin-top:.1rem;}
.good{color:var(--good);}
.warn{color:var(--warn);}
.danger{color:var(--danger);}
.neutral{color:var(--text);}

.stars{color:var(--accent2);}

.penalties{font-size:.7rem;color:var(--warn);margin-top:.5rem;line-height:1.6;}
.penalties span{display:block;}
.penalties span::before{content:"⚠ ";}

/* empty / loading / error */
#empty{text-align:center;padding:5rem 2rem;color:var(--muted);}
#empty p{font-size:.85rem;line-height:1.8;}
#loading{display:none;text-align:center;padding:4rem;color:var(--muted);}
.spinner{width:30px;height:30px;border:2px solid var(--border);border-top-color:var(--accent);
  border-radius:50%;animation:spin .7s linear infinite;margin:0 auto 1rem;}
@keyframes spin{to{transform:rotate(360deg);}}
.error-box{background:#1a0e0e;border:1px solid #5c1e1e;border-radius:6px;padding:1rem 1.25rem;color:var(--danger);font-size:.8rem;line-height:1.7;}

/* bar visualisation */
.bar-row{display:flex;align-items:center;gap:.6rem;font-size:.68rem;margin-top:.5rem;}
.bar-label{color:var(--muted);width:68px;flex-shrink:0;letter-spacing:.05em;}
.bar-track{flex:1;height:4px;background:var(--border);border-radius:2px;overflow:hidden;}
.bar-fill{height:100%;border-radius:2px;transition:width .4s ease;}

@media(max-width:860px){
  main{grid-template-columns:1fr;}
  aside{border-right:none;border-bottom:1px solid var(--border);}
}
</style>
</head>
<body>

<header>
  <h1>Course<span>Compass</span></h1>
  <p>Hybrid Content + Knowledge Recommender · Penalty Re-Ranking</p>
</header>

<main>
<aside>
  <div>
    <label>Skill Interests / Query</label>
    <textarea id="query" placeholder="e.g. machine learning, Python, data analysis, deep learning">machine learning python data analysis</textarea>
  </div>

  <div>
    <label>Difficulty Level</label>
    <select id="difficulty">
      <option value="">Any</option>
      {% for d in difficulties %}<option value="{{ d }}">{{ d }}</option>{% endfor %}
    </select>
  </div>

  <div class="row">
    <div>
      <label>Certificate Type</label>
      <select id="cert_type">
        <option value="">Any</option>
        {% for c in cert_types %}<option value="{{ c }}">{{ c }}</option>{% endfor %}
      </select>
    </div>
    <div>
      <label>Organization</label>
      <select id="org">
        <option value="">Any</option>
        {% for o in orgs %}<option value="{{ o }}">{{ o }}</option>{% endfor %}
      </select>
    </div>
  </div>

  <div>
    <label>Results (top-N)</label>
    <div class="range-row">
      <input type="range" id="top_n" min="3" max="20" value="8" oninput="document.getElementById('top_n_val').textContent=this.value">
      <span class="range-val" id="top_n_val">8</span>
    </div>
  </div>

  <div>
    <label>CBF Weight <span style="color:var(--muted)">(0–1, KBF = 1 − CBF)</span></label>
    <div class="range-row">
      <input type="range" id="cbf_w" min="0.3" max="0.9" step="0.05" value="0.7"
             oninput="document.getElementById('cbf_val').textContent=parseFloat(this.value).toFixed(2)">
      <span class="range-val" id="cbf_val">0.70</span>
    </div>
  </div>

  <div>
    <label>Rating Threshold</label>
    <div class="range-row">
      <input type="range" id="r_thresh" min="2.0" max="4.5" step="0.1" value="3.5"
             oninput="document.getElementById('r_thresh_val').textContent=parseFloat(this.value).toFixed(1)">
      <span class="range-val" id="r_thresh_val">3.5</span>
    </div>
  </div>

  <div>
    <label>Min Enrollment Threshold</label>
    <select id="enroll_thresh">
      <option value="500">500</option>
      <option value="1000" selected>1,000</option>
      <option value="5000">5,000</option>
      <option value="10000">10,000</option>
    </select>
  </div>

  {% if load_error %}
  <div class="error-box">⚠ Dataset error: {{ load_error }}<br>Set <code>COURSERA_CSV</code> env variable to CSV path.</div>
  {% endif %}

  <button id="go" onclick="search()">→ Recommend Courses</button>
</aside>

<section id="results">
  <div id="results-header" style="display:none">
    <h2 id="res-title">Results</h2>
    <span id="res-meta"></span>
  </div>
  <div id="loading"><div class="spinner"></div><p>Scoring courses…</p></div>
  <div id="cards"></div>
  <div id="empty">
    <p>Enter your skill interests and hit<br><strong style="color:var(--accent)">→ Recommend Courses</strong><br>to get personalised results.</p>
  </div>
</section>
</main>

<script>
function starStr(r){
  if(!r) return '—';
  const full=Math.round(r);
  return '★'.repeat(full)+'☆'.repeat(5-full)+` ${r.toFixed(1)}`;
}
function scoreColor(v,max){
  const p=v/max;
  if(p>0.6) return 'good';
  if(p>0.3) return 'warn';
  return 'neutral';
}
function penaltyColor(p){
  if(p>=0.95) return 'good';
  if(p>=0.75) return 'warn';
  return 'danger';
}
function fmtEnroll(n){
  if(n>=1e6) return (n/1e6).toFixed(1)+'M';
  if(n>=1e3) return (n/1e3).toFixed(1)+'k';
  return n.toString();
}

async function search(){
  const btn=document.getElementById('go');
  btn.disabled=true;
  document.getElementById('loading').style.display='block';
  document.getElementById('cards').innerHTML='';
  document.getElementById('empty').style.display='none';
  document.getElementById('results-header').style.display='none';

  const payload={
    query:       document.getElementById('query').value,
    difficulty:  document.getElementById('difficulty').value,
    cert_type:   document.getElementById('cert_type').value,
    organization:document.getElementById('org').value,
    top_n:       parseInt(document.getElementById('top_n').value),
    cbf_weight:  parseFloat(document.getElementById('cbf_w').value),
    r_threshold: parseFloat(document.getElementById('r_thresh').value),
    e_threshold: parseInt(document.getElementById('enroll_thresh').value),
  };

  try{
    const res=await fetch('/recommend',{
      method:'POST',
      headers:{'Content-Type':'application/json'},
      body:JSON.stringify(payload)
    });
    const data=await res.json();
    document.getElementById('loading').style.display='none';

    if(data.error){
      document.getElementById('cards').innerHTML=`<div class="error-box">⚠ ${data.error}</div>`;
      btn.disabled=false; return;
    }

    const results=data.results||[];
    document.getElementById('results-header').style.display='flex';
    document.getElementById('res-title').textContent=`Top ${results.length} Recommendations`;
    document.getElementById('res-meta').textContent=
      `query: "${payload.query.slice(0,40)}…" · ${data.total_scored} courses scored`;

    if(results.length===0){
      document.getElementById('cards').innerHTML='<div class="error-box">No courses matched your constraints. Try relaxing the filters.</div>';
      btn.disabled=false; return;
    }

    const maxHybrid=Math.max(...results.map(r=>r.hybrid_score));

    const html=results.map(r=>{
      const skills=r.skills.split(',').slice(0,5).map(s=>
        `<span class="pill pill-skill">${s.trim()}</span>`).join('');
      const penalties=r.penalty_reasons.length
        ? `<div class="penalties">${r.penalty_reasons.map(p=>`<span>${p}</span>`).join('')}</div>` : '';

      const barCBF=Math.round((r.cbf_score/(maxHybrid||1))*100);
      const barFinal=Math.round((r.final_score/(Math.max(...results.map(x=>x.final_score))||1))*100);

      return `
      <div class="card">
        <div class="card-rank">#${r.rank}</div>
        <div class="card-title">${r.title}</div>
        <div class="card-org">${r.organization||'—'}</div>
        <div class="pills">
          ${r.difficulty?`<span class="pill pill-diff">${r.difficulty}</span>`:''}
          ${r.certificate_type?`<span class="pill pill-cert">${r.certificate_type}</span>`:''}
          ${skills}
        </div>
        <div class="scores">
          <div class="score-box">
            <div class="val stars">${starStr(r.rating)}</div>
            <div class="lbl">Rating</div>
          </div>
          <div class="score-box">
            <div class="val neutral">${fmtEnroll(r.enrolled)}</div>
            <div class="lbl">Enrolled</div>
          </div>
          <div class="score-box">
            <div class="val ${penaltyColor(r.penalty_factor)}">${(r.penalty_factor*100).toFixed(0)}%</div>
            <div class="lbl">Quality</div>
          </div>
        </div>
        <div class="bar-row">
          <span class="bar-label">Relevance</span>
          <div class="bar-track"><div class="bar-fill" style="width:${barCBF}%;background:var(--accent);"></div></div>
          <span style="font-size:.68rem;color:var(--muted);width:36px;text-align:right">${r.cbf_score.toFixed(3)}</span>
        </div>
        <div class="bar-row">
          <span class="bar-label">Final Score</span>
          <div class="bar-track"><div class="bar-fill" style="width:${barFinal}%;background:var(--accent2);"></div></div>
          <span style="font-size:.68rem;color:var(--muted);width:36px;text-align:right">${r.final_score.toFixed(3)}</span>
        </div>
        ${penalties}
      </div>`;
    }).join('');

    document.getElementById('cards').innerHTML=html;
  }catch(e){
    document.getElementById('loading').style.display='none';
    document.getElementById('cards').innerHTML=`<div class="error-box">Request failed: ${e.message}</div>`;
  }
  btn.disabled=false;
}
</script>
</body>
</html>"""


@app.route("/")
def index():
    return render_template_string(
        HTML,
        difficulties=difficulties,
        cert_types=cert_types,
        orgs=organizations,
        load_error=LOAD_ERROR,
    )


@app.route("/recommend", methods=["POST"])
def recommend():
    if REC is None:
        return jsonify({"error": f"Dataset not loaded: {LOAD_ERROR}"}), 500

    body = request.get_json(force=True)

    query        = body.get("query", "").strip()
    difficulty   = body.get("difficulty", "")
    cert_type    = body.get("cert_type", "")
    organization = body.get("organization", "")
    top_n        = int(body.get("top_n", 10))
    cbf_weight   = float(body.get("cbf_weight", 0.7))
    r_threshold  = float(body.get("r_threshold", 3.5))
    e_threshold  = int(body.get("e_threshold", 1000))

    if not query:
        return jsonify({"error": "Query cannot be empty."}), 400

    # apply thresholds dynamically
    REC.rating_threshold     = r_threshold
    REC.enrollment_threshold = e_threshold

    results = REC.recommend(
        query=query,
        difficulty=difficulty,
        certificate_type=cert_type,
        organization=organization,
        top_n=top_n,
        cbf_weight=cbf_weight,
        kbf_weight=round(1.0 - cbf_weight, 2),
    )

    return jsonify({
        "results":      results,
        "total_scored": len(results),
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000)
