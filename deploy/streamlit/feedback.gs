// Run setup once in the Apps Script editor bound to the private tracker.
function setup() {
  const book = SpreadsheetApp.getActiveSpreadsheet();
  if (!book.getSheetByName("Feedback")) throw new Error("Missing Feedback tab");
  const props = PropertiesService.getScriptProperties();
  props.setProperty("BOOK_ID", book.getId());
  if (!props.getProperty("FEEDBACK_SECRET")) {
    props.setProperty("FEEDBACK_SECRET", Utilities.getUuid() + Utilities.getUuid());
  }
}

function doPost(e) {
  const reply = ok => ContentService.createTextOutput(JSON.stringify({ok}))
    .setMimeType(ContentService.MimeType.JSON);
  try {
    if (e.postData.contents.length > 16384) return reply(false);
    const {secret, answers} = JSON.parse(e.postData.contents);
    const props = PropertiesService.getScriptProperties();
    if (typeof secret !== "string" || secret.length < 32 ||
        secret !== props.getProperty("FEEDBACK_SECRET")) return reply(false);
    if (!Array.isArray(answers) || answers.length !== 5 ||
        !answers.every(v => typeof v === "string") ||
        !["Good", "Mixed", "Poor"].includes(answers[0]) ||
        !["Yes", "Maybe", "No", ""].includes(answers[3]) ||
        [10, 600, 300, 10, 120].some((max, i) => Array.from(answers[i]).length > max)) {
      return reply(false);
    }
    const sheet = SpreadsheetApp.openById(props.getProperty("BOOK_ID")).getSheetByName("Feedback");
    const safe = answers.map(v => /^[=+@-]/.test(v.trimStart()) ? "'" + v : v);
    sheet.appendRow([new Date().toISOString(), ...safe]);
    SpreadsheetApp.flush();
    return reply(true);
  } catch {
    return reply(false);
  }
}
