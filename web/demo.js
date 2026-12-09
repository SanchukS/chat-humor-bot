const get = id => document.getElementById(id);
const fixture = JSON.parse(get("fixture").textContent);
const percent = new Intl.NumberFormat("ru", {style:"percent", maximumFractionDigits:1});
const messages = fixture.messages;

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
const picker = get("anchor");
messages.forEach((m, i) => picker.add(new Option((i + 1) + ". " + m.text, String(i))));
picker.value = String(Math.max(0, messages.findIndex(m => m.text === "Ахаха")));
function showSelection() {
  draw(fixture.results[picker.value]);
}
picker.addEventListener("change", showSelection);
showSelection();
