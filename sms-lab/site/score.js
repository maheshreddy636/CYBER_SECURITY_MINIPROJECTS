'use strict';
// This module has no DOM dependency. The training script and test suite define the contract.
function tokenize(text) {
  return text.toLowerCase()
    .replace(/(?:https?:\/\/|www\.)\S+/g, ' <url> ')
    .replace(/[0-9]{5,}/g, ' <digits> ')
    .replace(/[0-9]+/g, ' <number> ')
    .replace(/[$£€₹]/g, ' <money> ')
    .replace(/!+/g, ' <bang> ')
    .match(/<(?:url|digits|number|money|bang)>|[a-z]{2,}/g) || [];
}

function scoreMessage(raw, model) {
  const counts = new Map(), tokens = tokenize(raw);
  for (const term of tokens) {
    if (Object.hasOwn(model.terms, term)) counts.set(term, (counts.get(term) || 0) + 1);
  }
  if (!counts.size) return {score:null, coverage:0, evidence:[]};
  let sum = 0, known = 0;
  const evidence = [];
  for (const [term,count] of counts) {
    const [idf,weight] = model.terms[term];
    const value = (1 + Math.log(count)) * idf;
    known += count;
    sum += value * value;
    evidence.push({term, effect:weight * value});
  }
  let logit = model.bias;
  for (const item of evidence) {
    item.effect /= Math.sqrt(sum);
    logit += item.effect;
  }
  evidence.sort((a,b)=>Math.abs(b.effect)-Math.abs(a.effect));
  return {score:1/(1+Math.exp(-logit)),coverage:known/tokens.length,evidence};
}
if (typeof module !== 'undefined') module.exports = {scoreMessage,tokenize};
