"""Inherited fixture-only network guard, including multiprocessing spawn."""
import ipaddress
import json
import os
from pathlib import Path
import socket
import subprocess
import webbrowser

if os.environ.get('VOSTAVO_FIXTURE_GUARD_LOG'):
    guard_log = Path(os.environ['VOSTAVO_FIXTURE_GUARD_LOG'])
    def record(event):
        with guard_log.open('a') as log:
            log.write(json.dumps({'pid': os.getpid(), event: True}) + '\n')

    def blocked_browser_open(*_args, **_kwargs):
        record('browser_blocked')
        return False
    blocked_browser_open.__vostavo_fixture_guard__ = True
    webbrowser.open = blocked_browser_open
    webbrowser.open_new = blocked_browser_open
    webbrowser.open_new_tab = blocked_browser_open

    native_openers = {'open', 'xdg-open', 'start', 'explorer.exe'}
    def is_native_open(command):
        if isinstance(command, (list, tuple)):
            executable = str(command[0]) if command else ''
        else:
            executable = str(command).strip().split(' ', 1)[0]
        return Path(executable).name.lower() in native_openers
    original_popen = subprocess.Popen
    def guarded_popen(command, *args, **kwargs):
        if is_native_open(command):
            record('native_open_blocked')
            raise PermissionError('Fixture blocked external app launch')
        return original_popen(command, *args, **kwargs)
    subprocess.Popen = guarded_popen
    original_system = os.system
    def guarded_system(command):
        if is_native_open(command):
            record('native_open_blocked')
            raise PermissionError('Fixture blocked external app launch')
        return original_system(command)
    os.system = guarded_system
    if hasattr(os, 'startfile'):
        os.startfile = lambda *_args, **_kwargs: (_ for _ in ()).throw(PermissionError('Fixture blocked external app launch'))

    def local(host):
        if host in ('localhost', '', None):
            return True
        try:
            return ipaddress.ip_address(host).is_loopback
        except ValueError:
            return False
    original_connect = socket.socket.connect
    original_connect_ex = socket.socket.connect_ex
    original_resolve = socket.getaddrinfo
    def connect(self, address):
        if self.family != socket.AF_UNIX and not local(address[0]):
            raise PermissionError('Fixture blocked non-loopback connection')
        return original_connect(self, address)
    def connect_ex(self, address):
        if self.family != socket.AF_UNIX and not local(address[0]):
            raise PermissionError('Fixture blocked non-loopback connection')
        return original_connect_ex(self, address)
    def resolve(host, *args, **kwargs):
        if not local(host):
            raise PermissionError('Fixture blocked non-loopback DNS')
        return original_resolve(host, *args, **kwargs)
    socket.socket.connect = connect
    socket.socket.connect_ex = connect_ex
    socket.getaddrinfo = resolve
    with socket.socket() as probe:
        try:
            probe.connect(('192.0.2.1', 443))
        except PermissionError:
            record('guard')
        else:
            raise RuntimeError('Fixture guard inactive')

# Optional local coverage instrumentation; never required by production or CI fixtures.
if os.environ.get('COVERAGE_PROCESS_START'):
    import coverage
    coverage.process_startup()
