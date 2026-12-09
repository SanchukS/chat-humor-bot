// Telegram Desktop uses locale-specific timestamps. Keep text across line breaks.
function parseTelegram(text) {
  function iso(raw) {
    const t = raw.trim().replace(/[\u00a0\u202f]/g, " ");
    const m = /^(\d{1,4})([.\/-])(\d{1,2})\2(\d{2,4}),?\s+(\d{1,2}):(\d{2})(?::(\d{2}))?(?:\s*([AP]M))?$/i.exec(t);
    if (!m) return null;
    let year, month, day;
    if (m[1].length === 4) [year, month, day] = [+m[1], +m[3], +m[4]];
    else {
      year = +m[4] + (m[4].length === 2 ? 2000 : 0);
      if (m[2] === "/" && +m[1] <= 12 && (+m[3] > 12 || m[8]))
        [month, day] = [+m[1], +m[3]];
      else [day, month] = [+m[1], +m[3]];
    }
    let hour = +m[5];
    if (m[8] && (hour < 1 || hour > 12)) return null;
    if (m[8]) hour = hour % 12 + (m[8].toUpperCase() === "PM" ? 12 : 0);
    const minute = +m[6], second = +(m[7] || 0);
    if (hour > 23 || minute > 59 || second > 59 || month < 1 || month > 12 ||
        day < 1 || day > new Date(Date.UTC(year, month, 0)).getUTCDate()) return null;
    const two = n => String(n).padStart(2, "0");
    return year+"-"+two(month)+"-"+two(day)+"T"+two(hour)+":"+two(minute)+":"+two(second);
  }
  const msgs = [];
  for (const line of text.replace(/^\uFEFF/, "").split(/\r?\n/)) {
    const normal = /^(.+?),?\s+\[([^\]]+)\]\s*(.*)$/.exec(line);
    const reverse = normal ? null : /^\[([^\]]+)\]\s+(.+?):\s*(.*)$/.exec(line);
    const stamp = normal ? iso(normal[2]) : reverse ? iso(reverse[1]) : null;
    if (stamp) {
      msgs.push({author:(normal ? normal[1] : reverse[2]).trim(), time:stamp,
                 text:normal ? normal[3] : reverse[3]});
    } else if (msgs.length) msgs[msgs.length - 1].text += "\n" + line;
    else if (line.trim()) throw Error("Не распознан заголовок первого сообщения. Скопируйте реплики вместе с именами и временем.");
  }
  if (!msgs.length) throw Error("Вставьте сообщения с заголовками, как в примере.");
  for (const [i, msg] of msgs.entries()) {
    msg.text = msg.text.trim();
    if (!msg.text) throw Error("У сообщения №" + (i+1) + " отсутствует текст.");
  }
  return msgs;
}
