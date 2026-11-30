#!/usr/bin/env python3
"""比赛当天的一键启动：先检查，再交给 finals_start.py（录屏 + 底盘、导航、RViz、识别四个窗口）。练习脚本会录导航包
（rosbag，培训：查到算作弊）、存原图，比赛不用它，用这个（src/sc_finals/race.py）。在车的桌面上（或 NoMachine 里）的终端运行：

  rosrun sc_finals race_start.py judge_host:=<大屏顶部那行，如 192.0.2.10:8080>
                                 [map:=定位用的图 costmap_map:=规划用的图 mission:=比赛配置 team:=队名 …]
                                 [--yes] [--skip-hello] [--dry-run]

- judge_host 必须给（现场公布）；只写 IP 时补上 http:// 和端口 8080。
- 地图两张：map 给 AMCL 定位（墙在场地板子实际的位置），costmap_map 给规划（墙压在白线上）；在场地上定了以后写进
  ~/sc_site/race.env（每行 名字=值，如 map=venue_b42），以后只给 judge_host 就行。没写的用学校沙盘的。
- 检查：ROS 还没开、没在录包、两张图和比赛配置都在、红外模块在、裁判机 /api/hello 自检（不触发计时）、磁盘够。
  有 ✗ 就不开；都过了列出要运行的命令，按回车才开（--yes 不问；--skip-hello 不自检裁判机；--dry-run 只列命令）。
- 开好以后：识别终端出现"准备就绪"，裁判示意开始时运行 rosrun sc_finals go.sh；一轮完了或救援时在识别窗口 Ctrl-C，
  再按它问的回车（跑完了是开下一轮，没跑完是救援续跑，src/sc_finals/rounds.py）；比赛完 finals_start.py stop 停录屏。
"""
import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'src'))

from sc_finals import race  # noqa: E402

MARK = {race.OK: '✓', race.WARN: '!', race.FAIL: '✗'}


def main(argv=None, probe=None, call=subprocess.call, ask=input):
    ap = argparse.ArgumentParser(description='比赛当天的一键启动：先检查，再录屏 + 四个窗口')
    ap.add_argument('--yes', action='store_true', help='检查都过了就开，不问')
    ap.add_argument('--skip-hello', action='store_true', help='不自检裁判机（连不上也开）')
    ap.add_argument('--dry-run', action='store_true', help='只检查、列出命令，什么都不开')
    a, rest = ap.parse_known_args(sys.argv[1:] if argv is None else argv)
    env_path = os.path.expanduser(race.ENV_FILE)
    settings, extra, errors = race.race_args(rest, race.read_env(env_path))
    if errors:
        for e in errors:
            print('✗ ' + e)
        return 2
    print('比赛启动（%s%s）：' % ('读了 ' + env_path if os.path.isfile(env_path) else '没有 ' + env_path,
                              '，其余用学校沙盘的' if not os.path.isfile(env_path) else ''))
    for key, _ in race.DEFAULTS:
        print('  %-14s %s' % (key, settings[key]))
    rows = race.checks(settings, probe or race.Probe(), skip_hello=a.skip_hello)
    for level, text in rows:
        print('  %s %s' % (MARK[level], text))
    if any(level == race.FAIL for level, _ in rows):
        print('有 ✗ 的项，没有开。改好再运行一次。')
        return 1
    cmd = [sys.executable, os.path.join(HERE, 'finals_start.py')] + race.launch_args(settings, extra)
    print('要运行：' + ' '.join(cmd[1:]))
    if a.dry_run:
        return call(cmd + ['--dry-run'])
    if not a.yes:
        try:
            ask('核对无误按回车开始（Ctrl-C 取消）：')
        except (KeyboardInterrupt, EOFError):
            print('\n取消了，什么都没开。')
            return 1
    rc = call(cmd)
    if rc == 0:
        print('下一步：识别终端出现"准备就绪"后，裁判示意开始时运行 rosrun sc_finals go.sh；一轮完了或救援时在识别窗口'
              ' Ctrl-C，再按它问的回车（跑完了：开下一轮；没跑完：救援续跑）；比赛完运行 rosrun sc_finals finals_start.py stop'
              ' 停录屏。')
    return rc


if __name__ == '__main__':
    sys.exit(main())
