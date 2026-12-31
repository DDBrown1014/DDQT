"""日誌與警報。每件事都寫一行 JSON，之後才查得到當時為什麼買賣。這裡不記金鑰、帳號"""
import json, os, pathlib, time, urllib.request
class Log:
    def __init__(s, folder, notify=None): s.f = pathlib.Path(folder) / 'log.jsonl'; s.f.parent.mkdir(parents=True, exist_ok=True); s.notify = notify or webhook
    def __call__(s, what, level='紀錄', **k):
        with s.f.open('a') as f: f.write(json.dumps(dict(t=time.strftime('%FT%TZ', time.gmtime()), level=level, what=what) | k, ensure_ascii=False, default=str) + '\n')
        if level == '警報':
            try: s.notify(f'{what} {k}')
            except Exception as e: print('警報送不出去', type(e).__name__)   # 通知壞掉不可以讓下單程式跟著停在一半
def webhook(text):
    u = os.environ.get('DDQT_ALERT_URL')   # 【人工確認】通知網址放環境變數，不寫進檔案。沒設定就只印在畫面上
    if not u: return print('警報：', text)
    urllib.request.urlopen(urllib.request.Request(u, json.dumps(dict(text=text), ensure_ascii=False).encode(), {'Content-Type': 'application/json'}), timeout=10)
