"""The 识别 window of the one-key start (finals_start.py rounds; 11-22, user: "开始做"): finals_node for one round after
another, no command typed. The second round and a round resumed after a rescue used to need a long roslaunch line typed
into this window (the field sheet's 救援 step 4) inside a 15-minute slot (rules p4: two rounds of 5 minutes and the
preparation, 15 minutes in all). Now, whenever finals.launch ends (Ctrl-C after "本轮已结束", or at a rescue), the window
looks at the round it ran and asks:
- the round finished (summary.txt in its directory): Enter starts a new round (the second one);
- it did not (progress.json, no summary.txt: a rescue): Enter resumes it (resume:=, the clock going on from that
  round's start, mission.Runner.load_progress); n Enter starts a new round instead;
- it never started (no go.sh before the Ctrl-C): Enter starts it again.
q Enter or Ctrl-D leaves the loop; Ctrl-C at the question does not. Each time finals.launch ends, what move_base still
has is cancelled (finals_node cancels its own goal on a clean stop; this covers a node killed hard)."""
import datetime
import json
import os
import re
import signal
import subprocess
import time

LAUNCH = ['roslaunch', 'sc_finals', 'finals.launch', 'vendor:=false', 'camera:=false']     # only finals_node
CANCEL = ['rostopic', 'pub', '-1', '/move_base/cancel', 'actionlib_msgs/GoalID', '{}']
STAMP = re.compile(r'^\d{8}-\d{6}$')            # report.Reporter.start: <out>/<YYYYmmdd-HHMMSS>, named at the go signal
NEW, RESUME, QUIT = 'new', 'resume', 'quit'
FINISHED, UNFINISHED, NONE = 'finished', 'unfinished', 'none'


def arg_value(args, name, default=''):
    """The value of name:=value among roslaunch arguments (the last one given), else default."""
    value = default
    for a in args:
        if a.startswith(name + ':='):
            value = a.split(':=', 1)[1]
    return value


def without(args, name):
    return [a for a in args if not a.startswith(name + ':=')]


def stamp(t):
    return datetime.datetime.fromtimestamp(t).strftime('%Y%m%d-%H%M%S')


def round_dir(out_root, since, resumed=None):
    """The directory of the round finals_node just ran: the one it resumed, else the newest <YYYYmmdd-HHMMSS> under
    out_root named at or after `since` (the stamp of its launch: an older one is another round's), else None (the go
    signal never came)."""
    if resumed:
        return os.path.expanduser(resumed)
    root = os.path.expanduser(out_root)
    try:
        names = sorted(n for n in os.listdir(root)
                       if STAMP.match(n) and n >= since and os.path.isdir(os.path.join(root, n)))
    except OSError:
        return None
    return os.path.join(root, names[-1]) if names else None


def round_state(path, now):
    """(FINISHED | UNFINISHED | NONE, what to say about it). UNFINISHED: progress.json without summary.txt, so it can be
    resumed; NONE: no directory, or one without progress.json (nothing to resume)."""
    if not path or not os.path.isdir(path):
        return NONE, '还没出发'
    if os.path.isfile(os.path.join(path, 'summary.txt')):
        return FINISHED, '跑完了（结果在 %s）' % path
    try:
        with open(os.path.join(path, 'progress.json'), encoding='utf-8') as f:
            p = json.load(f)
        since = now - float(p['t0_wall'])
    except (OSError, ValueError, KeyError, TypeError):
        return NONE, '出发了但没有进度记录（%s），续跑不了' % path
    return UNFINISHED, '没跑完（%s：出发以来 %.0f s，做完 %d 站%s）' % (
        path, since, len(p.get('done') or []), '，已泊车' if p.get('parked') else '')


def question(state, text):
    if state == UNFINISHED:
        return ('这一轮%s。\n救援续跑：车放回出发区（车头朝第一个红绿灯），手柄按 SELECT 交还工控机，再按回车'
                '（接着这一轮做，用时从这一轮出发算）；\n开新的一轮输入 n 回车；不开了输入 q 回车：' % text)
    if state == FINISHED:
        return '这一轮%s。\n下一轮：车摆回出发区（车头朝第一个红绿灯），按回车开新的一轮；不开了输入 q 回车：' % text
    return '这一轮%s。按回车重新开；不开了输入 q 回车：' % text


def choose(state, answer):
    """What an answer means: NEW, RESUME, QUIT, or None (ask again)."""
    a = answer.strip().lower()
    if a in ('q', 'quit', 'exit', '退出'):
        return QUIT
    if a == '':
        return RESUME if state == UNFINISHED else NEW
    if a in ('n', 'new', '新'):
        return NEW
    if a in ('r', '续') and state == UNFINISHED:
        return RESUME
    return None


def run_child(cmd):
    """Run cmd in this terminal until it ends; its exit code. Ctrl-C reaches it from the terminal (same process group)
    and stops it; here it must not end the loop, nor kill the child (subprocess.call does on KeyboardInterrupt). A
    handler, not SIG_IGN: an ignored SIGINT is inherited and roslaunch would ignore Ctrl-C too."""
    old = signal.signal(signal.SIGINT, lambda *a: None)
    try:
        p = subprocess.Popen(cmd)
        while True:
            try:
                return p.wait()
            except KeyboardInterrupt:
                continue
    finally:
        signal.signal(signal.SIGINT, old)


def cancel_goals():
    """Cancel what move_base still has, in the background (rostopic waits about 3 s for its subscribers)."""
    try:
        subprocess.Popen(CANCEL, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         start_new_session=True)
    except OSError:
        pass


def main(args, spawn=run_child, ask=input, cancel=cancel_goals, clock=time.time, say=print, again=''):
    """args: the finals.launch arguments (finals_start.py gives the 识别 window's); again: the command that starts this
    loop again, said when it is left. Returns the last roslaunch exit code."""
    base, resume = without(args, 'resume'), arg_value(args, 'resume') or None
    out_root = arg_value(args, 'out', '~/sc_finals_out')
    n = 0
    while True:
        n += 1
        if n > 1:
            say('==== 识别第 %d 次启动：%s ====' % (n, '救援续跑，接着 %s' % resume if resume else '新的一轮'))
        since = stamp(clock())
        rc = spawn(LAUNCH + base + (['resume:=' + resume] if resume else []))
        cancel()
        path = round_dir(out_root, since, resume)
        state, text = round_state(path, clock())
        what = None
        while what is None:
            try:
                answer = ask(question(state, text))
            except EOFError:
                answer = 'q'
            except KeyboardInterrupt:
                say('\n（Ctrl-C 不会关掉这里；不开了输入 q 回车）')
                continue
            what = choose(state, answer)
            if what is None:
                say('没看懂"%s"：直接回车，或者输入 %sq 再回车。' % (answer.strip(), 'n、' if state == UNFINISHED else ''))
        if what == QUIT:
            say('识别不再开了。%s' % ('要再开就运行：' + again if again else ''))
            return rc
        resume = path if what == RESUME else None
