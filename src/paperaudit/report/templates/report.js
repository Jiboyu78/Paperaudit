/* PaperAudit report behaviour — inlined, no external resources. */
(function () {
  "use strict";

  var DATA = window.__PAPERAUDIT__ || { claims: [] };
  var byId = {};
  var i;
  for (i = 0; i < (DATA.claims || []).length; i += 1) {
    byId[DATA.claims[i].id] = DATA.claims[i];
  }

  var listEl = document.getElementById("claim-list");
  var panelEl = document.getElementById("evidence-panel");
  var filterEl = document.getElementById("claim-filter");
  var noMatchEl = document.getElementById("no-match");

  if (!listEl || !panelEl) {
    return;
  }

  function el(tag, className, text) {
    var node = document.createElement(tag);
    if (className) {
      node.className = className;
    }
    if (text !== undefined && text !== null) {
      node.textContent = String(text);
    }
    return node;
  }

  function fact(container, key, value) {
    if (value === undefined || value === null || value === "") {
      return;
    }
    var wrap = el("span", "fact");
    wrap.appendChild(el("span", "k", key));
    wrap.appendChild(el("span", "v", value));
    container.appendChild(wrap);
  }

  function chip(status, label) {
    return el("span", "chip st-" + (status || "unset"), label || status || "unset");
  }

  function renderEvidence(claim) {
    var wrap = el("div", "ev-list");
    var items = claim.evidence || [];

    if (!items.length) {
      wrap.appendChild(el("p", "muted", "该声明没有记录证据。 / No evidence was recorded for this claim."));
      return wrap;
    }

    items.forEach(function (ev) {
      var item = el("div", "ev");
      var head = el("button", "ev-head");
      head.type = "button";
      head.setAttribute("aria-expanded", "false");

      head.appendChild(el("span", "ev-kind kind-" + ev.kind, ev.kind));
      head.appendChild(el("span", "ev-loc", ev.location || ev.path || "—"));
      if (ev.via) {
        head.appendChild(el("span", "ev-via", "via " + ev.via));
      }
      head.appendChild(el("span", "ev-via", "▾"));

      var more = el("div", "ev-more");
      more.hidden = true;

      if (ev.snippet) {
        var pre = el("pre", "ev-snippet");
        pre.textContent = ev.snippet;
        more.appendChild(pre);
      }

      var meta = el("div", "ev-meta");
      fact(meta, "path", ev.path);
      fact(meta, "lines", ev.line_start === null || ev.line_start === undefined
        ? ""
        : (ev.line_end && ev.line_end !== ev.line_start
          ? ev.line_start + "-" + ev.line_end
          : String(ev.line_start)));
      fact(meta, "via", ev.via);
      fact(meta, "kind", ev.kind);
      more.appendChild(meta);

      if (ev.note) {
        more.appendChild(el("p", "ev-note", ev.note));
      }

      head.addEventListener("click", function () {
        var open = item.classList.toggle("open");
        more.hidden = !open;
        head.setAttribute("aria-expanded", open ? "true" : "false");
      });

      item.appendChild(head);
      item.appendChild(more);
      wrap.appendChild(item);
    });

    return wrap;
  }

  function renderClaim(claim) {
    panelEl.textContent = "";

    var head = el("div", "panel-head");
    head.appendChild(chip(claim.status, claim.status_label_zh + " / " + claim.status_label_en));
    head.appendChild(el("span", "panel-id mono", claim.id));
    panelEl.appendChild(head);

    panelEl.appendChild(el("h3", "panel-title", claim.text));

    var facts = el("div", "panel-facts");
    fact(facts, "kind", claim.kind);
    fact(facts, "page", claim.page);
    fact(facts, "section", claim.section);
    fact(facts, "confidence", claim.confidence);
    fact(facts, "reachability", claim.reachability);
    fact(facts, "falsifiable", claim.falsifiable ? "yes" : "no");
    panelEl.appendChild(facts);

    if (claim.quote) {
      panelEl.appendChild(el("blockquote", "panel-quote", claim.quote));
    }
    if (claim.reasoning) {
      panelEl.appendChild(el("p", "panel-reasoning", claim.reasoning));
    }

    panelEl.appendChild(el("h4", "panel-sub", "证据 / Evidence (" + (claim.evidence || []).length + ")"));
    panelEl.appendChild(renderEvidence(claim));
  }

  function select(claimId, item) {
    var claim = byId[claimId];
    if (!claim) {
      return;
    }
    var items = listEl.querySelectorAll(".claim-item");
    var j;
    for (j = 0; j < items.length; j += 1) {
      items[j].classList.toggle("active", items[j].getAttribute("data-claim-id") === claimId);
    }
    if (item && item.scrollIntoView) {
      item.scrollIntoView({ block: "nearest" });
    }
    renderClaim(claim);
  }

  listEl.addEventListener("click", function (event) {
    var target = event.target;
    var item = null;
    while (target && target !== listEl) {
      if (target.classList && target.classList.contains("claim-item")) {
        item = target;
        break;
      }
      target = target.parentNode;
    }
    if (!item) {
      return;
    }
    select(item.getAttribute("data-claim-id"), item);
  });

  if (filterEl) {
    filterEl.addEventListener("input", function () {
      var needle = filterEl.value.trim().toLowerCase();
      var items = listEl.querySelectorAll(".claim-item");
      var visible = 0;
      var j;
      for (j = 0; j < items.length; j += 1) {
        var haystack = (items[j].getAttribute("data-search") || "").toLowerCase();
        var match = needle === "" || haystack.indexOf(needle) !== -1;
        items[j].hidden = !match;
        if (match) {
          visible += 1;
        }
      }
      if (noMatchEl) {
        noMatchEl.hidden = visible !== 0;
      }
    });
  }

  var first = listEl.querySelector(".claim-item");
  if (first) {
    select(first.getAttribute("data-claim-id"), first);
  }
})();
