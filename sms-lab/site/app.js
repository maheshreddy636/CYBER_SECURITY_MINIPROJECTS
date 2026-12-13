'use strict';
const find = id => document.getElementById(id);
const slider = find('threshold'), message = find('message');
const samples = [
  'You have a new voicemail. Call now to listen.',
  'You have won a free prize! Claim your reward now. Call 12345.',
  'I finished the project report. Shall we meet in the library at 3?'
];
const labels = {'<url>':'Web address', '<digits>':'Long number', '<money>':'Currency sign',
  '<bang>':'Exclamation', '<number>':'Number'};
function inspect() {
  const raw = message.value;
  const {score, coverage, evidence} = scoreMessage(raw, SMS_MODEL);
  const flag = score !== null && score >= Number(slider.value) / 100;
  const verdict = score === null ? (raw.trim() ? 'No recognized terms' : 'Enter a message')
    : flag ? 'Flag for review' : 'Below threshold';
  find('verdict').textContent = verdict;
  find('verdict').className = flag ? 'warm' : '';
  find('score').textContent = score === null ? '—' : (score*100).toFixed(1) + ' / 100';
  find('scoreBar').style.width = ((score || 0) * 100) + '%';
  find('scoreBar').style.background = flag ? 'var(--orange)' : 'var(--cool)';
  find('cutMark').style.left = slider.value + '%';
  find('explain').textContent = score === null
    ? 'The model needs familiar English words or symbols to give a score.'
    : 'Recognized ' + Math.round(coverage*100) + '% of tokens. ' +
    (coverage < .5 ? 'Low coverage makes the score less informative.' : 'A score is a review signal, never a safety guarantee.');
  find('words').replaceChildren();
  const peak = Math.max(.01,...evidence.map(item=>Math.abs(item.effect)));
  for (const {term,effect} of evidence.slice(0,4)) {
    const row = document.createElement('li'), label = document.createElement('span');
    const track = document.createElement('div'), bar = document.createElement('i'), v = document.createElement('strong');
    label.textContent = Object.hasOwn(labels,term) ? labels[term] : term;
    const up = effect >= 0;
    bar.style.width = 50 * Math.abs(effect) / peak + '%';
    bar.className = up ? 'up' : 'down';
    v.className = up ? 'warm' : '';
    v.textContent = (up ? '+' : '')+effect.toFixed(2);
    track.append(bar); row.append(label,track,v); find('words').append(row);
  }
  document.querySelectorAll('[data-sample]').forEach(el=>el.setAttribute('aria-pressed',String(samples[el.dataset.sample]===raw)));
}
// Compare on the same messages, rather than subtracting aggregate accuracies.
function compareModels(cutoff) {
  const rows = SMS_MODEL.paired[cutoff - 1];
  let disagreements = 0;
  let both = 0;
  for (const [label,row] of Object.entries(rows)) {
    const a = row.logistic_only;
    const b = row.naive_bayes_only;
    disagreements += a + b;
    both += row.both;
    const marks = document.createDocumentFragment();
    for (let i = 0; i < a + b; i++) {
      const square = document.createElement('i');
      square.className = i < a ? 'logistic' : 'bayes';
      marks.append(square);
    }
    find(label + 'Dots').replaceChildren(marks);
    const shared = label === 'spam' ? 'Both missed ' : 'Both flagged ';
    find(label + 'Text').textContent =
      'Logistic regression alone got ' + a + ' right. Naive Bayes alone got ' +
      b + ' right. ' + shared + row.neither + '.';
  }
  find('pairLabel').textContent = 'Cutoff ' + cutoff + '  /  ' + disagreements + ' disagreements';
  const errors = rows.spam.neither + rows.legitimate.neither;
  find('agreement').textContent = 'The models agreed on ' +
    (both + errors).toLocaleString('en-US') + ' messages. They were both wrong on ' + errors + ' of them.';
}

function change() {
  const t = Number(slider.value), c = SMS_MODEL.sweep[t-1];
  const {tp,fp,fn} = c;
  compareModels(t);
  find('cutVal').textContent = t;
  for (const key of ['tp','fp','fn','tn']) find(key).textContent = c[key];
  const percent = (a,b) => b ? (a*100/b).toFixed(1)+'%' : '—';
  find('precision').textContent = percent(tp,tp+fp);
  find('recall').textContent = percent(tp,tp+fn);
  find('f1').textContent = (2*tp/(2*tp+fp+fn)).toFixed(3);
  const delta = (n,more,less) => Math.abs(n)+' '+(n>0 ? more : less);
  const base = SMS_MODEL.report.test.logistic_selected;
  let changes=[];
  if (fp!==base.fp) changes.push(delta(fp-base.fp,'more','fewer')+' false '+(Math.abs(fp-base.fp)===1?'alarm':'alarms'));
  if (fn!==base.fn) changes.push(delta(fn-base.fn,'more','fewer')+' missed spam '+(Math.abs(fn-base.fn)===1?'message':'messages'));
  find('tradeoff').textContent = t===56
    ? 'At the selected cutoff, '+(tp+fp)+' messages need review. Try 80 to see the cost of fewer false alarms.'
    : changes.length ? 'Compared with 56, this setting produces '+changes.join(' and ')+'.'
    : 'This setting yields the same test counts as the selected cutoff of 56.';
  inspect();
}
document.querySelectorAll('[data-sample]').forEach(btn=>btn.addEventListener('click',()=>{
  message.value=samples[btn.dataset.sample];inspect();
}));
find('clear').onclick=()=>{message.value='';inspect();message.focus()};
find('eighty').onclick = () => {slider.value = 80; change()};
find('reset').onclick=()=>{slider.value=SMS_MODEL.report.threshold_percent;change()};
message.addEventListener('input',inspect);
slider.addEventListener('input',change);
message.value = samples[0];
const requestedCutoff = new URLSearchParams(window.location.search).get('cutoff');
if (/^[1-9]\d?$/.test(requestedCutoff || '')) {
  slider.value = requestedCutoff;
}
change();
