"""tools/car_setup.sh picks the vendor workspace the car really uses (found on the car 2026-11-11: ~/BOT/ holds the vendor
workspaces of six car models and a plain find took SERGEANT's; this car uses ~/robot_ws -> ~/BOT/MO-ASSEMBOTS-X/robot_ws,
named in ~/.mobot_model_env too). `car_setup.sh vendor` prints the workspace and how it was found."""
import os
import shutil
import subprocess
import sys

import pytest

SETUP = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tools', 'car_setup.sh')
MODELS = ('SERGEANT', 'GUARDER_C', 'MO-ASSEMBOTS-PRO5_LD', 'GUARDER_B', 'MO-ASSEMBOTS-X', 'SERGEANT_WG')
pytestmark = pytest.mark.skipif(sys.platform == 'win32' or not shutil.which('bash'), reason='needs bash on Linux')


def car_home(tmp_path, link=True, model_env=True, models=MODELS):
    home = tmp_path / 'home'
    for m in models:
        ws = home / 'BOT' / m / 'robot_ws'
        (ws / 'src' / 'mobot_nav').mkdir(parents=True)
        (ws / 'src' / 'mobot_nav' / 'package.xml').write_text('<package><name>mobot_nav</name></package>\n')
        (ws / 'devel').mkdir()
        (ws / 'devel' / 'setup.bash').write_text('')
    home.mkdir(exist_ok=True)
    if link:
        os.symlink(str(home / 'BOT' / 'MO-ASSEMBOTS-X' / 'robot_ws'), str(home / 'robot_ws'))
    if model_env:
        (home / '.mobot_model_env').write_text('export MOBOT_MODEL=MO-ASSEMBOTS-X\n')
    return home


def vendor(home, *args, **env):
    e = {k: v for k, v in os.environ.items() if k not in ('MOBOT_MODEL', 'SC_VENDOR_WS')}
    e.update(HOME=str(home), **env)
    out = subprocess.run(['bash', SETUP, 'vendor'] + list(args), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=e,
                         universal_newlines=True, timeout=120)
    lines = out.stdout.strip().splitlines()
    return out.returncode, lines[0] if lines else '', '\n'.join(lines[1:])


def real(home, model):
    return os.path.realpath(str(home / 'BOT' / model / 'robot_ws'))


def test_the_robot_ws_link_wins(tmp_path):
    home = car_home(tmp_path)
    rc, ws, how = vendor(home)
    assert rc == 0 and ws == real(home, 'MO-ASSEMBOTS-X') and '~/robot_ws' in how


def test_the_model_file_without_the_link(tmp_path):
    home = car_home(tmp_path, link=False)
    rc, ws, how = vendor(home)
    assert rc == 0 and ws == real(home, 'MO-ASSEMBOTS-X') and 'MOBOT_MODEL' in how
    rc, ws, how = vendor(home, MOBOT_MODEL='GUARDER_B')                    # the variable of the shell first
    assert ws == real(home, 'GUARDER_B')


def test_a_search_prefers_this_car_model_and_says_so(tmp_path):
    home = car_home(tmp_path, link=False, model_env=False)
    rc, ws, how = vendor(home)
    assert rc == 0 and ws == real(home, 'MO-ASSEMBOTS-X') and '6 个' in how and '--vendor-ws' in how


def test_one_workspace_found_by_searching(tmp_path):
    home = car_home(tmp_path, link=False, model_env=False, models=('SERGEANT',))
    rc, ws, how = vendor(home)
    assert rc == 0 and ws == real(home, 'SERGEANT') and how == '（全盘找到）'


def test_given_workspace(tmp_path):
    home = car_home(tmp_path)
    rc, ws, how = vendor(home, '--vendor-ws', str(home / 'BOT' / 'GUARDER_C' / 'robot_ws'))
    assert ws == real(home, 'GUARDER_C') and 'vendor-ws' in how
    rc, ws, how = vendor(home, SC_VENDOR_WS=str(home / 'BOT' / 'SERGEANT_WG' / 'robot_ws'))
    assert ws == real(home, 'SERGEANT_WG')


def test_no_workspace(tmp_path):
    home = tmp_path / 'empty'
    home.mkdir()
    rc, ws, how = vendor(home)
    assert rc == 1 and '找不到' in ws


def test_the_start_command_printed_after_install_names_the_mission_outside_the_package():
    """Field sheet, 11-15: `install` ended with `finals_start.py map:=... judge_host:=...`; typed as printed, the round
    runs on the package's config/mission.yaml, which has the placeholder poses. The printed command names the mission
    kept outside the package (~/sc_site/mission.yaml, not overwritten by a new package) and the DWA values of 11-13."""
    with open(SETUP, encoding='utf-8') as f:
        text = f.read()
    starts = [line for line in text.splitlines() if 'rosrun sc_finals finals_start.py map:=' in line]
    assert starts
    for line in starts:
        assert r'mission:=\$HOME/sc_site/mission.yaml' in line
        assert 'dwa_min_vel_theta:=0.6' in line and 'dwa_acc_lim_x:=0.6' in line
