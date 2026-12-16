const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const test = require("node:test");

test("Apps Script writes only authorized answers as literal text", () => {
  const rows = [];
  const props = new Map();
  const book = {
    getId: () => "test",
    getSheetByName: name => name === "Feedback" && {appendRow: row => rows.push(row)},
  };
  const app = vm.createContext({
    SpreadsheetApp: {getActiveSpreadsheet: () => book, openById: id => id === "test" && book, flush() {}},
    PropertiesService: {getScriptProperties: () => ({
      getProperty: key => props.get(key), setProperty: (key, value) => props.set(key, value),
    })},
    Utilities: {getUuid: () => "x".repeat(36)},
    ContentService: {MimeType: {}, createTextOutput: text => ({setMimeType: () => JSON.parse(text).ok})},
  });
  vm.runInContext(fs.readFileSync("deploy/streamlit/feedback.gs", "utf8"), app);
  app.setup();
  const secret = props.get("FEEDBACK_SECRET");
  const answers = ["Mixed", "=1+1", "More examples", "Maybe", ""];
  const send = data => app.doPost({postData: {contents: JSON.stringify(data)}});
  assert.equal(send({answers}), false);
  assert.equal(send({answers, secret: "wrong".repeat(10)}), false);
  assert.equal(send({answers: [...answers, "extra"], secret}), false);
  assert.equal(send({answers: ["Good", "x".repeat(601), "", "", ""], secret}), false);
  assert.equal(send({answers, secret}), true);
  assert.equal(rows.length, 1);
  assert.deepEqual(Array.from(rows[0]).slice(1), ["Mixed", "'=1+1", "More examples", "Maybe", ""]);
});
