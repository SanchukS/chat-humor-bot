const get = id => document.getElementById(id);
const fixture = JSON.parse(get("fixture").textContent);
const percent = new Intl.NumberFormat("ru", {style:"percent", maximumFractionDigits:1});
let mode = "", messages = [], request = null;

function cancel() {
  if (request) request.abort();
  request = null;
  get("analyze").disabled = !endpoint();
  get("status").textContent = "";
}
function element(tag, text) {
  const node = document.createElement(tag);
  node.textContent = text;
  return node;
}
function draw(result = null) {
  const anchor = Number(get("anchor").value);
  get("summary").hidden = !result;
  if (result) {
    get("verdict").textContent = result.humor_probability >= result.humor_threshold
      ? "Модель считает ситуацию смешной" : "Модель считает ситуацию несмешной";
    get("numbers").textContent = "Оценка CEDR: " + percent.format(result.humor_probability)
      + " · порог: " + percent.format(result.humor_threshold)
      + " · выбрано сообщений: " + result.selected.length + " из " + messages.length + ".";
  }
  get("legend").textContent = result ? "Цветом выделены слова выбранных сообщений. E5 с графом ответов присваивает одну оценку всей реплике. Якорная реплика входит в ситуацию всегда. Порог отбора: " + percent.format(result.membership_threshold) + "." : "Проверьте границы сообщений и выберите якорную реплику.";
  const list = get("messages");
  list.replaceChildren();
  messages.forEach((m, i) => {
    const row = element("li", "");
    row.append(element("small", (i+1) + " · " + m.author + (m.time ? " · " + m.time.replace("T"," ") : "") + (anchor === i ? " · Якорь" : "")));
    const body = element("p", "");
    if (result && result.selected.includes(i)) body.append(element("mark", m.text));
    else body.textContent = m.text;
    row.append(body);
    if (result && i !== anchor) row.append(element("small","Связь с якорем: " + percent.format(result.scores[i])));
    list.append(row);
  });
}
function prepare(rows) {
  messages = rows;
  const anchor = get("anchor");
  anchor.replaceChildren();
  rows.forEach((m,i) => anchor.add(new Option((i+1) + ". " + m.author + " — " + m.text.slice(0,90), String(i))));
  const laugh = rows.findIndex(m => /(?:(?:[ап]?х[ап]){2,}|х[ие]х|😂|🤣)/iu.test(m.text));
  anchor.value = String(Math.max(laugh, 0));
  get("dialog").hidden = false;
  get("server").hidden = mode !== "custom";
  get("analyze").hidden = mode !== "custom";
  draw(mode === "sample" ? fixture.results[anchor.value] : null);
}
function changeMode(value) {
  cancel();
  mode = value;
  for (const id of ["sample","custom"]) get(id).setAttribute("aria-pressed", String(id === mode));
  get("editor").hidden = mode !== "custom";
  get("parse-error").textContent = "";
  get("dialog").hidden = true;
  if (mode === "sample") prepare(fixture.messages);
  else get("paste").focus();
}
for (const id of ["sample","custom"]) get(id).onclick = () => changeMode(id);
get("paste").oninput = () => { cancel(); get("dialog").hidden = true; get("parse-error").textContent = ""; };
get("parse").onclick = () => {
  cancel();
  try {
    prepare(parseTelegram(get("paste").value));
    get("parse-error").textContent = "";
  } catch (e) {
    get("dialog").hidden = true;
    get("parse-error").textContent = e.message;
  }
};
get("anchor").onchange = () => {
  cancel();
  draw(mode === "sample" ? fixture.results[get("anchor").value] : null);
};
function endpoint() {
  const raw = get("endpoint").value.trim();
  if (!raw) return null;
  try {
    const url = new URL(raw, location.href);
    const loopback = ["localhost","127.0.0.1","[::1]"].includes(url.hostname);
    if (url.username || url.password || !(url.protocol === "https:" || (loopback && url.protocol === "http:"))) return null;
    return url;
  } catch { return null; }
}
const configured = document.querySelector('meta[name="demo-api"]').content;
const local = ["localhost","127.0.0.1","[::1]"].includes(location.hostname);
get("endpoint").value = configured || (local ? new URL("/predict", location.origin).href : "");
get("endpoint").oninput = () => {
  cancel();
  const url = endpoint();
  get("destination").textContent = url ? "При запуске текст и время сообщений будут отправлены на " + url.origin + ". Имена заменяются номерами участников." :
    "Укажите адрес запущенного сервера моделей. До нажатия кнопки переписка обрабатывается в этой вкладке.";
  get("analyze").disabled = !url;
};
get("endpoint").oninput();
get("analyze").onclick = async () => {
  const url = endpoint();
  if (!url) { get("status").textContent = "Введите адрес сервера моделей."; return; }
  cancel();
  const pending = new AbortController();
  request = pending;
  get("analyze").disabled = true;
  get("status").textContent = "Модели обрабатывают диалог…";
  const names = new Map();
  const data = messages.map(m => {
    if (!names.has(m.author)) names.set(m.author,"S" + (names.size+1));
    return {...m, author:names.get(m.author)};
  });
  try {
    const response = await fetch(url.href, {method:"POST", headers:{"Content-Type":"application/json"},
      credentials:"omit", redirect:"error", signal:pending.signal, body:JSON.stringify({messages:data, anchor:Number(get("anchor").value)})});
    if (!response.ok) throw Error("Сервер вернул HTTP " + response.status + ".");
    const r = await response.json();
    if (![r.humor_probability,r.humor_threshold,r.membership_threshold].every(isProbability)
        || !Array.isArray(r.scores) || r.scores.length !== messages.length || !r.scores.every(isProbability)
        || !Array.isArray(r.selected) || !r.selected.every(i => Number.isInteger(i) && i >= 0 && i < messages.length))
      throw Error("Некорректный ответ сервера.");
    if (request === pending) { draw(r); get("status").textContent = ""; }
  } catch (e) {
    if (request === pending) get("status").textContent = e instanceof TypeError ?
      "Не удалось связаться с сервером. Проверьте адрес и доступность сервера моделей." : e.message;
  } finally {
    if (request === pending) { request = null; get("analyze").disabled = false; }
  }
};
function isProbability(x) { return Number.isFinite(x) && x >= 0 && x <= 1; }
