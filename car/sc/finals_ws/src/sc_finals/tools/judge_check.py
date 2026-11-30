"""Check the connection to the referee machine (裁判机) before a round.

  python3 judge_check.py --host http://192.0.2.10:8080 --team 神临          # /api/hello only (does not start the clock)
  python3 judge_check.py --host http://127.0.0.1:8080 --team 神临 --report     # also one test upload with a picture

The host is the line shown at the top of the big screen. --report sends a real upload that shows up on the
big screen: use it with tools/fake_judge.py, and with the real referee machine only when the referees say so.
On the car: ~/sc_finals_venv/bin/python tools/judge_check.py ... (that environment has requests).
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'src'))

from sc_finals.judge import Judge, news_line  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description='检查车和裁判机能不能连通')
    ap.add_argument('--host', required=True, help='裁判机地址，抄大屏顶部那行，如 http://192.0.2.10:8080')
    ap.add_argument('--team', required=True, help='队名，和比赛时 launch 的 team 一模一样')
    ap.add_argument('--report', action='store_true', help='再发一条测试上报（会显示在大屏上）')
    a = ap.parse_args()
    judge = Judge(a.host, a.team)
    ok, text = judge.hello()
    print('[裁判] 自检%s：%s' % ('成功' if ok else '失败', text))
    if a.report:
        import numpy as np
        picture = np.full((240, 320, 3), 200, np.uint8)
        judge.report('sign', '测试上报：前方是禁止直行指示牌', [picture], extra='judge_check.py 测试')
        left = judge.flush(20.0)
        for row in judge.news():
            print(news_line(row))
        if left:
            print('[裁判] 20 s 内没发完')
        ok = ok and judge.counts['ok'] == 1
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
