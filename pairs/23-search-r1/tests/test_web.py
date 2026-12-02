import shutil
import subprocess
import sys
import threading
import unittest
from html.parser import HTMLParser
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.request import urlopen

PAIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PAIR))
import demo


class Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.elements = {}
        self.labels = set()

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            self.elements[attrs["id"]] = (tag, attrs)
        if tag == "label":
            self.labels.add(attrs.get("for"))


class WebTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), demo.handler_for(demo.DemoEngine.fixture()))
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.url = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.thread.join()
        cls.server.server_close()

    def test_served_assets_and_accessible_controls(self):
        for path, mime in [("/", "text/html"), ("/styles.css", "text/css"), ("/app.js", "text/javascript")]:
            with self.subTest(path=path), urlopen(self.url + path) as response:
                self.assertEqual(response.headers.get_content_type(), mime)
                body = response.read().decode()
                if path == "/":
                    page = Page()
                    page.feed(body)
                    self.assertTrue({"dataset", "mode", "qid", "query-text", "baseline"} <= page.labels)
                    for name, tag in {"run": "button", "metrics": "table", "trace": "details",
                                      "agent-ranking": "ol", "baseline-ranking": "ol"}.items():
                        self.assertEqual(page.elements[name][0], tag)
                    self.assertIn("provenance", page.elements)
                    self.assertEqual(page.elements["live-status"][1]["role"], "status")
                if path == "/app.js":
                    self.assertNotIn("innerHTML", body)

    @unittest.skipUnless(shutil.which("node"), "client state check requires Node")
    def test_replacement_aborts_and_rejects_late_callbacks(self):
        script = """
const assert = require('node:assert/strict');
const {createRequests, queryPayload} = require('./web/app.js');
const state = createRequests();
const old = state.begin();
const next = state.begin();
assert(next.version > old.version);
assert(old.signal.aborted);
assert(!next.signal.aborted);
assert(!state.current(old));
assert(state.current(next));
assert.deepEqual(queryPayload('fixture','benchmark','q1','ignored'),
                 {dataset:'fixture', mode:'benchmark', qid:'q1'});
assert.deepEqual(queryPayload('fixture','free_text','ignored',' example '),
                 {dataset:'fixture', mode:'free_text', text:'example'});
"""
        subprocess.run(["node", "-e", script], cwd=PAIR, check=True)
