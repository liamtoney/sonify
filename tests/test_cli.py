import shutil
import subprocess

import imageio_ffmpeg
import pytest


def test_cli_help():
    subprocess.run(['sonify', '--help'], check=True, stdout=subprocess.DEVNULL)


@pytest.mark.skipif(not shutil.which('ffprobe'), reason='requires ffprobe')
@pytest.mark.parametrize(
    'option, metadata, expected',
    [
        ('--extract-version', 'artist=sonify, v1.2', 'sonify, v1.2\n'),
        ('--extract-call', "comment=sonify('A | B')", "sonify('A | B')\n"),
        ('--extract-call', 'artist=sonify, v1.2', ''),
    ],
)
def test_cli_extract(tmp_path, option, metadata, expected):
    movie = tmp_path / 'test movie.mp4'
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            '-loglevel',
            'error',
            '-f',
            'lavfi',
            '-i',
            'color=size=16x16',
            '-frames:v',
            '1',
            '-metadata',
            metadata,
            movie,
        ],
        check=True,
    )
    result = subprocess.run(
        ['sonify', option, movie], check=True, capture_output=True, text=True
    )
    assert result.stdout == expected


def test_cli_extract_error(tmp_path):
    result = subprocess.run(
        ['sonify', '--extract-version', tmp_path / 'missing.mp4'],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert 'ffprobe' in result.stderr
    assert not result.stdout
