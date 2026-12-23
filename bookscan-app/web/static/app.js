// One page, showing one view at a time. Views are the [data-for] sections.

const $ = (id) => document.getElementById(id);
const RECENT_KEY = "bookscan.recent";

const state = {
  wanted: [], // a list, so a reading list can be added; the page asks for one for now
  photo: null,
  scan: null, // { id, spines }
  books: [],
  match: null, // the match for the first wanted book
  selected: null, // the spine the visitor is looking at
  request: null, // aborts the scan in progress
};

// ---------- Moving between views ----------

function show(view, { replace = false } = {}) {
  history[replace ? "replaceState" : "pushState"]({ view }, "", `#${view}`);
  display(view);
}

function display(view) {
  if (view !== "scanning") state.request?.abort();
  document.body.dataset.view = view;
  for (const section of document.querySelectorAll("[data-for]")) {
    section.classList.toggle("current", section.dataset.for === view);
  }
  render(view);
  window.scrollTo(0, 0);
  // Moving focus to the heading makes screen readers announce the new view.
  document.querySelector(`[data-for="${view}"] h1`).focus({ preventScroll: true });
}

window.addEventListener("popstate", (event) => display(reachable(event.state?.view ?? "find")));

// The nearest view that still has what it needs, for the Back and Forward buttons.
function reachable(view) {
  if (view === "find" || !state.wanted.length) return "find";
  if (view === "no-books" && state.scan) return view;
  if (view === "scan" || !state.match) return "scan";
  if (["scanning", "failed", "no-books"].includes(view)) return resultView();
  if (view === "found" && state.selected === null) return resultView();
  if (view === "matches" && state.match.status !== "possible") return resultView();
  return view;
}

function resultView() {
  if (state.match.status === "found") state.selected = state.match.spine_ids[0];
  return { found: "found", possible: "matches", not_seen: "not-seen" }[state.match.status];
}

document.addEventListener("click", (event) => {
  const target = event.target.closest("[data-go]");
  if (!target) return;
  event.preventDefault();
  const view = target.dataset.go;
  if (view === "not-these") state.selected = null;
  show(view === "result" ? resultView() : view);
});

// ---------- Search ----------

$("find-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const wanted = $("wanted").value.trim();
  if (!wanted) return;
  state.wanted = [wanted];
  remember(wanted);
  show("scan");
});

function recent() {
  try {
    const saved = JSON.parse(localStorage.getItem(RECENT_KEY));
    return Array.isArray(saved) ? saved.filter((item) => typeof item === "string") : [];
  } catch {
    return [];
  }
}

function remember(wanted) {
  const others = recent().filter((item) => item.toLowerCase() !== wanted.toLowerCase());
  try {
    localStorage.setItem(RECENT_KEY, JSON.stringify([wanted, ...others].slice(0, 5)));
  } catch {
    // Private browsing can block storage. Searching still works.
  }
}

// ---------- Scan ----------

// Only phones and tablets open a camera from a file input.
$("take-photo").hidden = !matchMedia("(pointer: coarse)").matches;
$("upload-photo").classList.toggle("main", $("take-photo").hidden);
$("take-photo").addEventListener("click", () => $("camera").click());
$("upload-photo").addEventListener("click", () => $("file").click());
$("retry").addEventListener("click", scan);

for (const input of [$("camera"), $("file")]) {
  input.addEventListener("change", () => {
    const [file] = input.files;
    if (!file) return;
    URL.revokeObjectURL($("photo-image").src);
    $("photo-image").src = URL.createObjectURL(file);
    state.photo = file;
    input.value = ""; // so choosing the same photo again still counts
    scan();
  });
}

// A file the browser can't open would show as a broken image.
$("photo-image").addEventListener("error", () => $("photo").classList.add("unreadable"));
$("photo-image").addEventListener("load", () => $("photo").classList.remove("unreadable"));

async function scan() {
  const request = new AbortController();
  Object.assign(state, { scan: null, books: [], match: null, selected: null });
  show("scanning");
  state.request = request;
  try {
    const form = new FormData();
    form.append("photo", state.photo);
    state.scan = await send("/api/scans", { method: "POST", body: form, signal: request.signal });
    if (!state.scan.spines.length) return show("no-books", { replace: true });
    render("scanning");

    const result = await send(`/api/scans/${state.scan.id}/search`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ wanted: state.wanted }),
      signal: request.signal,
    });
    state.books = result.books;
    state.match = result.matches[0];
    show(resultView(), { replace: true });
  } catch (error) {
    if (request.signal.aborted) return;
    $("failed-text").textContent = error.fromServer
      ? error.message
      : "Check your connection and try again. Your photo and search are still here.";
    show("failed", { replace: true });
  }
}

async function send(url, options) {
  const response = await fetch(url, options);
  const body = await response.json();
  if (!response.ok) throw Object.assign(new Error(body.error), { fromServer: true });
  return body;
}

// ---------- Drawing each view ----------

function render(view) {
  const count = state.scan?.spines.length ?? 0;
  const books = `${count} ${count === 1 ? "book" : "books"}`;

  $("wanted-bar").hidden = view === "find";
  $("wanted-label").textContent = state.wanted.join(", ");
  for (const button of document.querySelectorAll(".see-all")) {
    button.textContent = count === 1 ? "See the book we found" : `See all ${books}`;
  }

  const hasPhoto = Boolean(state.photo) && !["find", "scan"].includes(view);
  $("photo").toggleAttribute("hidden", !hasPhoto);
  $("illustration").toggleAttribute("hidden", hasPhoto);

  if (view === "find") renderRecent();
  if (view === "scanning") {
    $("scanning-title").textContent = state.scan ? "Reading the spines" : "Looking for books";
    $("scanning-text").textContent = state.scan
      ? `${books} found. Now reading the text.`
      : "This takes a few seconds.";
  }
  if (view === "found") renderFound();
  if (view === "matches") renderMatches();
  if (view === "shelf") renderShelf(books);
  drawOverlay(view);
}

function renderRecent() {
  const items = recent();
  $("recent").hidden = !items.length;
  $("recent-list").replaceChildren(
    ...items.map((item) =>
      row([item], () => {
        $("wanted").value = item;
        $("wanted").focus();
      }),
    ),
  );
}

function renderFound() {
  const id = state.selected;
  const text = bookText(id);
  $("found-place").textContent = place(id);
  $("found-spine").src = spineUrl(id);
  $("found-text").textContent = text
    ? `Text read from the spine: ${text}`
    : "We couldn't read the text on this spine.";
}

function renderMatches() {
  const ids = state.match.spine_ids;
  $("matches-title").textContent =
    ids.length === 1 ? "1 possible match" : `${ids.length} possible matches`;
  $("matches-list").replaceChildren(
    ...ids.map((id) => {
      const about = element("div");
      about.append(
        element("strong", { textContent: bookText(id) }),
        element("div", { className: "quiet", textContent: place(id) }),
      );
      const actions = element("div", { className: "actions" });
      actions.append(
        element("button", { type: "button", textContent: "This is it", onclick: () => choose(id) }),
      );
      const item = element("li");
      item.append(
        element("img", { className: "spine", src: spineUrl(id), alt: `Close-up of book ${id}` }),
        about,
        actions,
      );
      return item;
    }),
  );
}

function renderShelf(books) {
  $("shelf-title").textContent = `${books} on this shelf`;
  $("this-is-it").disabled = state.selected === null;
  $("shelf-list").replaceChildren(
    ...state.books.map(({ id, text }) => {
      const label = element("span", {
        textContent: text ?? "Couldn't read this one",
        className: text ? "" : "unread",
      });
      const item = row([element("b", { textContent: id }), label], (event) => {
        state.selected = id;
        for (const button of $("shelf-list").querySelectorAll("button")) {
          button.setAttribute("aria-pressed", String(button === event.currentTarget));
        }
        $("this-is-it").disabled = false;
        drawOverlay("shelf");
      });
      item.firstChild.setAttribute("aria-pressed", String(id === state.selected));
      return item;
    }),
  );
}

$("this-is-it").addEventListener("click", () => choose(state.selected));

function choose(id) {
  state.selected = id;
  show("found");
}

function drawOverlay(view) {
  const spines = state.scan?.spines ?? [];
  let marked = [];
  if (view === "matches") marked = state.match.spine_ids;
  if (["found", "shelf"].includes(view)) marked = [state.selected];
  const highlighted = spines.filter((spine) => marked.includes(spine.id));
  const outline = (spine) => `M${spine.outline.map((point) => point.join(" ")).join("L")}Z`;
  const paths = [];

  if (["scanning", "not-seen", "not-these", "shelf"].includes(view)) {
    paths.push(...spines.map((s) => path(outline(s), { stroke: "#ffffff", "stroke-width": 2 })));
  }
  if (["found", "matches"].includes(view)) {
    // Dim everything except the highlighted books.
    const holes = highlighted.map(outline).join("");
    paths.push(
      path(`M0 0H1V1H0Z${holes}`, { fill: "#000", "fill-opacity": 0.62, "fill-rule": "evenodd" }),
    );
  }
  paths.push(...highlighted.map((s) => path(outline(s), { stroke: "#ffe100", "stroke-width": 5 })));
  $("overlay").replaceChildren(...paths);

  $("numbers").replaceChildren(
    ...(view === "shelf" ? spines : []).map((spine) => {
      const [left, right] = spine.outline;
      const label = element("span", {
        textContent: spine.id,
        className: marked.includes(spine.id) ? "on" : "",
      });
      label.style.left = `${((left[0] + right[0]) / 2) * 100}%`;
      label.style.top = `${Math.max(left[1], right[1]) * 100}%`;
      return label;
    }),
  );
}

// ---------- Helpers ----------

const bookText = (id) => state.books.find((book) => book.id === id)?.text ?? "";
const spineUrl = (id) => `/api/scans/${state.scan.id}/spines/${id}.jpg`;

function place(id) {
  const position = state.scan.spines.findIndex((spine) => spine.id === id) + 1;
  if (position === 1) return "It's the first book we see from the left.";
  const rule = new Intl.PluralRules("en", { type: "ordinal" }).select(position);
  const ending = { one: "st", two: "nd", few: "rd", other: "th" }[rule];
  // "About", because a book the scan missed would shift the count.
  return `It's about the ${position}${ending} book from the left.`;
}

function element(tag, properties = {}) {
  return Object.assign(document.createElement(tag), properties);
}

function row(content, onclick) {
  const item = element("li");
  const button = element("button", { type: "button", onclick });
  button.append(...content);
  item.append(button);
  return item;
}

function path(d, attributes) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", "path");
  for (const [name, value] of Object.entries({ d, fill: "none", ...attributes })) {
    node.setAttribute(name, value);
  }
  return node;
}

show("find", { replace: true });
