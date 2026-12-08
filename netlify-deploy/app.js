const $ = id => document.getElementById(id);
const API_BASE = "https://textmind-api.onrender.com"; // Replace after deploying FastAPI.
const sample = "Natural language processing helps computers understand human language. Students are studying language models, and they are building useful applications with text data!";
$("sourceText").addEventListener("input", () => $("charCount").textContent = `${$("sourceText").value.length} characters`);
$("charCount").textContent = `${$("sourceText").value.length} characters`;
$("sampleBtn").addEventListener("click", () => { $("sourceText").value = sample; $("sourceText").dispatchEvent(new Event("input")); });
$("sequenceLength").addEventListener("input", e => $("lengthValue").textContent = e.target.value);
$("resetBtn").addEventListener("click", () => { $("results").hidden = true; window.scrollTo({top:0,behavior:"smooth"}); });

function esc(s){return String(s).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));}
function chips(items){return items.length ? items.map(x=>`<span class="chip">${esc(x)}</span>`).join("") : '<span class="muted">None</span>';}
function sequence(items){return items.map(n=>`<span class="num ${n===0?'zero':''}">${n}</span>`).join("");}
function tableRows(rows){return rows.map(r=>`<tr>${r.map(v=>`<td>${esc(v)}</td>`).join("")}</tr>`).join("");}
function render(data){
  $("sentences").innerHTML = data.sentences.map((s,i)=>`<div class="sentence"><span class="step">S${i+1}</span> &nbsp;${esc(s)}</div>`).join("");
  $("tokens").innerHTML=chips(data.tokens);
  $("filtered").innerHTML=chips(data.filtered_tokens);
  $("removed").innerHTML=chips(data.removed_stopwords);
  $("lemmaTable").innerHTML=tableRows(data.word_forms.map(x=>[x.word,x.stem,x.lemma]));
  $("posTable").innerHTML=tableRows(data.pos_tags.map(x=>[x.word,x.tag,x.description]));
  $("vocabTable").innerHTML=tableRows(data.vocabulary.map(x=>[x.word,x.index,x.count]));
  $("encoded").innerHTML=sequence(data.encoded_sequence);
  $("paddingSummary").textContent=`Target length: ${data.padding_length} · Original encoded length: ${data.encoded_sequence.length} · ${data.padding_action}`;
  $("padded").innerHTML=sequence(data.padded_sequence);
  $("onehot").innerHTML=data.one_hot.map((row,i)=>`<div class="vector-row"><span>${i+1}.</span><div class="vector">${row.map(bit=>`<i class="bit ${bit?'on':''}"></i>`).join("")}</div></div>`).join("");
  $("stats").innerHTML=[["SENTENCES",data.stats.sentences],["WORD TOKENS",data.stats.tokens],["AFTER FILTERING",data.stats.filtered_tokens],["VOCABULARY",data.stats.vocabulary_size]].map(([l,v])=>`<div class="stat"><b>${v}</b><span>${l}</span></div>`).join("");
  $("results").hidden=false;
  $("results").scrollIntoView({behavior:"smooth",block:"start"});
}
$("analyzeBtn").addEventListener("click", async()=>{
  const text=$("sourceText").value.trim();
  if(!text){$("status").textContent="Please enter some text first.";return;}
  const btn=$("analyzeBtn"); btn.disabled=true; btn.querySelector("span").textContent="Processing…"; $("status").textContent="Sending text to the Python NLP backend…";
  try{

    const response=await fetch(`${API_BASE}/analyze`,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({text,padding_length:Number($("sequenceLength").value)})});
    const data=await response.json();
    if(!response.ok) throw new Error(data.detail||"The backend returned an error.");
    render(data); $("status").textContent="Complete — processed by the Python NLP backend.";
  }catch(err){$("status").textContent=err.message; }
  finally{btn.disabled=false;btn.querySelector("span").textContent="Run preprocessing";}
});

// TEXTMIND tab navigation
function showTab(which){
  const insights = which === "insights";
  $("preprocessView").hidden = insights;
  $("sentimentView").hidden = !insights;
  $("preprocessTab").classList.toggle("active", !insights);
  $("sentimentTab").classList.toggle("active", insights);
}
$("preprocessTab").addEventListener("click", () => showTab("preprocess"));
$("sentimentTab").addEventListener("click", () => showTab("insights"));

// Plain-language sentiment and text insights
const insightSample = "I was really excited to try this service, but the delivery was late and customer support was unhelpful. The product itself is excellent, though, and I would consider buying it again if the service improves.";
$("insightSampleBtn").addEventListener("click", () => {
  $("insightText").value = insightSample;
  $("insightCharCount").textContent = insightSample.length + " characters";
});
$("insightText").addEventListener("input", () => {
  $("insightCharCount").textContent = $("insightText").value.length + " characters";
});
$("insightAnalyzeBtn").addEventListener("click", async () => {
  const text = $("insightText").value.trim();
  if (!text) { $("insightStatus").textContent = "Paste some text first."; return; }
  const btn = $("insightAnalyzeBtn");
  btn.disabled = true;
  btn.querySelector("span").textContent = "Understanding…";
  $("insightStatus").textContent = "Reading your text…";
  try {
    const response = await fetch(`${API_BASE}/insights`, {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({text})
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "Could not analyze this text.");
    $("sentimentLabel").textContent = data.sentiment;
    $("sentimentLabel").className = "sentiment-pill " + data.sentiment.toLowerCase();
    $("sentimentExplanation").textContent = data.sentiment_explanation + " Confidence: " + Math.round(data.confidence * 100) + "%.";
    $("insightSummary").textContent = data.summary;
    $("emotionTone").textContent = data.emotional_tone;
    $("keyPoints").innerHTML = data.key_points.map(point => `<li>${esc(point)}</li>`).join("");
    $("insightResults").hidden = false;
    $("insightResults").scrollIntoView({behavior:"smooth", block:"start"});
    $("insightStatus").textContent = "Done — here's the plain-English explanation.";
  } catch (err) {
    $("insightStatus").textContent = err.message;
  } finally {
    btn.disabled = false;
    btn.querySelector("span").textContent = "Understand this text";
  }
});
