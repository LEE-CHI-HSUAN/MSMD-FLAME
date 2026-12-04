"""Mux a rendered MP4 with its source WAV and verify both stream timelines."""
from fractions import Fraction
import av


def mux_audio(video, wav, output):
    with av.open(str(video)) as src, av.open(str(wav)) as sound, av.open(str(output), 'w') as dst:
        original = src.streams.video[0]
        picture = dst.add_stream_from_template(original)
        track = dst.add_stream('aac', rate=sound.streams.audio[0].rate)
        track.layout = 'mono'
        for packet in src.demux(original):
            if packet.dts is not None:
                packet.stream = picture
                dst.mux(packet)
        for frame in sound.decode(audio=0):
            for packet in track.encode(frame):
                dst.mux(packet)
        for packet in track.encode(None):
            dst.mux(packet)

    with av.open(str(output)) as merged, av.open(str(wav)) as source:
        v, a = merged.streams.video[0], merged.streams.audio[0]
        ref = source.streams.audio[0]
        duration = ref.duration * ref.time_base
        assert v.start_time == a.start_time == 0
        assert abs(v.duration*v.time_base - duration) < Fraction(1, v.average_rate)
        assert abs(a.duration*a.time_base - duration) <= Fraction(1, a.rate)
        print('Verified video/audio durations:', float(v.duration*v.time_base), float(a.duration*a.time_base))
