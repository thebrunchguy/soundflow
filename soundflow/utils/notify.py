import subprocess


def notify(title: str, message: str) -> None:
    try:
        # macOS notification via AppleScript
        script = f'display notification "{message}" with title "{title}"'
        subprocess.Popen(["osascript", "-e", script])
    except Exception:
        pass



