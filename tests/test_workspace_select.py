"""Regression: malformed </option value=...> made the dog option disappear."""
from html.parser import HTMLParser
from pathlib import Path
import unittest

class SelectParser(HTMLParser):
    def __init__(self):super().__init__();self.in_select=False;self.values=[]
    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        if tag=='select':self.in_select=a.get('id')=='workspace-species'
        if tag=='option' and self.in_select:self.values.append(a.get('value'))
    def handle_endtag(self,tag):
        if tag=='select':self.in_select=False

class WorkspaceSelectTests(unittest.TestCase):
    def test_browser_parser_receives_all_species_options(self):
        parser=SelectParser();parser.feed(Path('web/app.js').read_text())
        self.assertEqual(parser.values,['all','개','고양이'])
