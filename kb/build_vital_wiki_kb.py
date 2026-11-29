#!/usr/bin/env python3
"""Build compact Chinese knowledge cards from Wikipedia vital-article lists.

This uses the MediaWiki API instead of downloading full Wikipedia parquet dumps.
It collects the global Level-3 vital article list plus the Chinese-domain vital
article lists, resolves redirects/variants, fetches plaintext lead extracts, and
writes compact JSONL cards for the embedded PDF retriever.
"""
import argparse,json,re,time
from pathlib import Path

import requests

try:
    from opencc import OpenCC
    T2S=OpenCC('t2s')
    S2T=OpenCC('s2t')
except Exception:
    T2S=S2T=None

API="https://zh.wikipedia.org/w/api.php"
UA="llmpdf-research/0.1 (https://github.com/XTxiaoting14332/llmpdf)"
VITAL_PAGES=[
    "Wikipedia:基礎條目",
    "Wikipedia:中文領域基礎條目/人物",
    "Wikipedia:中文領域基礎條目/歷史",
    "Wikipedia:中文領域基礎條目/地理",
    "Wikipedia:中文領域基礎條目/文化",
]
FACT_RE=re.compile(r'全长|长度|海拔|人口|首都|面积|位于|地处|发源|流入|建立|成立|出生|逝世|发明|发现|作者|总面积|創立|创立')


def get_json(session,params,retries=4):
    last=None
    for attempt in range(retries):
        try:
            r=session.get(API,params=params,timeout=35)
            if r.status_code==200:
                return r.json()
            last=RuntimeError("HTTP %s: %s"%(r.status_code,r.text[:120]))
        except Exception as e:
            last=e
        time.sleep(1.5*(attempt+1))
    raise RuntimeError("MediaWiki API request failed: %r"%(last,))


def clean_text(s):
    s=re.sub(r'\[\d+\]|\[citation needed\]','',s or '')
    s=re.sub(r'\s+',' ',s).strip()
    return s


def shorten(text,limit=240):
    if len(text)<=limit:return text
    cut=text[:limit]
    pos=max(cut.rfind('。'),cut.rfind('！'),cut.rfind('？'))
    if pos>=70:return cut[:pos+1]
    pos=max(cut.rfind('，'),cut.rfind('；'),cut.rfind('、'))
    if pos>=70:return cut[:pos]+'。'
    return cut.rstrip('，；、 ')+'。'


def split_sentences(text):
    return re.findall(r'[^。！？]+[。！？]?',text or '')


def aliases_for(title):
    out=[]
    base=re.sub(r'\s*[（(].*?[）)]','',title).strip()
    if base and base!=title:out.append(base)
    for suffix in ('特别行政区','维吾尔自治区','壮族自治区','回族自治区','自治区','省','市'):
        if title.endswith(suffix):
            short=title[:-len(suffix)]
            if len(short)>=2 and short not in out:out.append(short)
            break
    return out


def add_alias(out,title,alias):
    alias=(alias or '').strip()
    if alias and alias!=title and alias not in out:out.append(alias)


def extract_seed_titles(session):
    seeds=[]
    for page in VITAL_PAGES:
        data=get_json(session,{'action':'parse','page':page,'prop':'wikitext','format':'json'})
        if 'parse' not in data:
            print('warning: missing seed page',page)
            continue
        text=data['parse']['wikitext']['*']
        before=len(seeds)
        if page=='Wikipedia:基礎條目':
            for line in text.splitlines():
                if not line.startswith('#'):continue
                for title in re.findall(r'\[\[([^\]|#]+)(?:#[^\]|]*)?(?:\|[^\]]*)?\]\]',line):
                    title=title.strip()
                    if title and ':' not in title:seeds.append(title)
        else:
            seeds.extend(x.strip() for x in re.findall(r'\{\{\s*[Vv]a\s*\|([^}|]+)',text) if x.strip())
        print('seed page',page,'titles',len(seeds)-before)
    dedup=[];seen=set()
    for title in seeds:
        if title not in seen:
            seen.add(title);dedup.append(title)
    return dedup


def fetch_extracts(session,titles,cache_path=None,refresh=False,repair_missing=False,no_fetch=False):
    cache={'pages':{},'redirect_aliases':{}}
    if cache_path and cache_path.exists() and not refresh:
        cache=json.loads(cache_path.read_text(encoding='utf-8'))
    if 'missing' not in cache:cache['missing']=[]
    if no_fetch:
        pending=[]
    elif repair_missing:
        # Earlier versions did not follow the extractor continuation limit and
        # therefore marked many valid pages missing when batches larger than 20
        # were used. Those keys are canonical page titles and can be retried
        # directly in batches of 20.
        pending=list(cache['missing'])
        cache['missing']=[]
    else:
        pending=[] if refresh else [x for x in titles if x not in cache['pages'] and x not in cache.get('missing',[])]
    if refresh:pending=list(titles)
    for start in range(0,len(pending),20):
        chunk=pending[start:start+20]
        data=get_json(session,{
            'action':'query','titles':'|'.join(chunk),'converttitles':'1','redirects':'1',
            'prop':'extracts','exintro':'1','explaintext':'1','exlimit':'max',
            'format':'json', 'formatversion':'2'
        })
        query=data.get('query',{})
        redirects=query.get('redirects',[])
        for red in redirects:
            cache['redirect_aliases'].setdefault(red.get('to',''),[])
            if red.get('from') and red['from'] not in cache['redirect_aliases'][red.get('to','')]:
                cache['redirect_aliases'][red.get('to','')].append(red['from'])
        returned=set()
        for page in query.get('pages',[]):
            title=page.get('title','')
            extract=page.get('extract','') or ''
            returned.add(title)
            if 'missing' in page or len(clean_text(extract))<30:
                if title not in cache['missing']:cache['missing'].append(title)
                continue
            cache['pages'][title]={'title':title,'extract':extract,'pageid':page.get('pageid')}
        print('fetched',min(start+20,len(pending)),'/',len(pending),'cached pages',len(cache['pages']))
        if cache_path:
            cache_path.parent.mkdir(parents=True,exist_ok=True)
            cache_path.write_text(json.dumps(cache,ensure_ascii=False),encoding='utf-8')
        time.sleep(0.15)
    return cache


def make_card(title,extract,redirect_aliases):
    parts=[clean_text(x) for x in re.split(r'\n\s*\n',extract or '') if clean_text(x)]
    if not parts:return None
    intro=shorten(parts[0],240)
    if len(intro)<40:return None
    facts=[];seen=set()
    for part in parts[:6]:
        for sent in split_sentences(part):
            sent=sent.strip()
            if len(sent)<12 or len(sent)>150 or sent in seen or sent in intro:continue
            if not FACT_RE.search(sent):continue
            seen.add(sent);facts.append(sent)
            if len(facts)>=4:break
        if len(facts)>=4:break
    aliases=aliases_for(title)
    for alias in redirect_aliases.get(title,[]):add_alias(aliases,title,alias)
    # Common Chinese short names that are not always represented as redirects
    # in the extracted canonical titles.
    manual_aliases={
        '中华人民共和国':['中国'],
        '阿尔伯特·爱因斯坦':['爱因斯坦'],
        '珠穆朗玛峰':['珠峰'],
        '珠穆朗瑪峰':['珠穆朗玛峰','珠峰'],
    }
    for alias in manual_aliases.get(title,[]):add_alias(aliases,title,alias)
    # Chinese Wikipedia canonical titles are mixed simplified/traditional.
    # Index both variants so either input script can retrieve the same card.
    for converter in (T2S,S2T):
        if converter is not None:add_alias(aliases,title,converter.convert(title))
    return {'t':title,'a':aliases,'s':intro,'f':facts,'u':'https://zh.wikipedia.org/wiki/'+title.replace(' ','_')}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('output',type=Path)
    ap.add_argument('--cache',type=Path,default=Path('kb/vital_extract_cache.json'))
    ap.add_argument('--refresh',action='store_true')
    ap.add_argument('--repair-missing',action='store_true')
    ap.add_argument('--no-fetch',action='store_true',help='reuse the cache without fetching article extracts')
    ap.add_argument('--limit',type=int,default=0)
    args=ap.parse_args()
    session=requests.Session();session.headers.update({'User-Agent':UA})
    seeds=extract_seed_titles(session)
    print('unique seed titles',len(seeds))
    cache=fetch_extracts(session,seeds,args.cache,args.refresh,args.repair_missing,args.no_fetch)
    redirect_aliases=cache.get('redirect_aliases',{})
    rows=[];seen=set()
    # Keep seed-list ordering where possible: resolve each seed through the fetched
    # canonical pages, then append any remaining canonical pages.
    canonical_by_seed={}
    for seed in seeds:
        if seed in cache['pages']:canonical_by_seed[seed]=seed
        else:
            for title,aliases in redirect_aliases.items():
                if seed in aliases and title in cache['pages']:canonical_by_seed[seed]=title;break
    ordered=[]
    for seed in seeds:
        title=canonical_by_seed.get(seed)
        if title and title not in seen:seen.add(title);ordered.append(title)
    for title in cache['pages']:
        if title not in seen:seen.add(title);ordered.append(title)
    for title in ordered:
        card=make_card(title,cache['pages'][title]['extract'],redirect_aliases)
        if card:rows.append(card)
        if args.limit and len(rows)>=args.limit:break
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('w',encoding='utf-8') as f:
        for row in rows:f.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')
    print(json.dumps({'rows':len(rows),'seed_titles':len(seeds),'bytes':args.output.stat().st_size},ensure_ascii=False))
    for row in rows[:3]:print(row['t'],row['s'][:160])


if __name__=='__main__':
    main()
