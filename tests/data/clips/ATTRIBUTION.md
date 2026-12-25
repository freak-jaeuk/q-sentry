# 시험 영상 출처

`people_720p*.mp4`는 사진 한 장을 1280×720 창으로 훑어 만든 H.264 클립이다(`tools/make_test_clips.py`).

- 사진: "Austin sends one to the outfield", 저작자 Librarygroover, [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/), https://www.flickr.com/photos/librarygroover/5931706250/ (COCO val2017의 000000192670.jpg)
- 바꾼 것: 사진(640×433)을 1596×1080으로 키우고, 세로 가운데에서 1280×720 부분을 왼쪽부터 오른쪽으로 옮겨 가며 잘라 H.264 영상으로 만들었다.

인코딩에는 개발용 PyAV의 libx264(GPL)를 썼다. 결과 클립은 시험 데이터일 뿐 제품에 넣지 않는다.
