#!/bin/zsh
# Synthesize a short two-voice German demo interview from the synthetic fixture.
set -e
cd "${0:A:h}"
D=tts; rm -rf $D; mkdir -p $D; : > $D/list.txt
awk 'NF' ../tests/fixtures/deid_synthetic_interview.txt | sed -n '3,4p;7,8p' > $D/turns.txt
i=0
while IFS= read -r line; do
  i=$((i+1))
  spk=$(echo "$line" | grep -o 'SPEAKER_0[01]')
  text=$(echo "$line" | sed 's/^[^)]*): //')
  v=Anna; [[ $spk == SPEAKER_01 ]] && v=Reed
  say -v "$v" -o $D/t$i.aiff "$text"
  ffmpeg -loglevel error -y -i $D/t$i.aiff -ar 16000 -ac 1 $D/t$i.wav
  ffmpeg -loglevel error -y -f lavfi -i anullsrc=r=16000:cl=mono -t 0.8 $D/s$i.wav
  print "file 't$i.wav'\nfile 's$i.wav'" >> $D/list.txt
done < $D/turns.txt
ffmpeg -loglevel error -y -f concat -safe 0 -i $D/list.txt -c:a aac -b:a 64k interview_demo.m4a
rm -rf $D
ffprobe -v error -show_entries format=duration -of csv=p=0 interview_demo.m4a
