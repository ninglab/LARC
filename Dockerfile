FROM pytorch/pytorch:2.7.1-cuda11.8-cudnn9-runtime
LABEL maintainer="Frazier N. Baker <baker.3239@buckeyemail.osu.edu>"

COPY . /larc
WORKDIR /larc

RUN pip install -e . && cd planners/MEEA && pip install -e rdchiral && pip install streamlit
RUN apt-get update && apt-get install -y \
    libxrender1 \
    libxext6

EXPOSE 8501
WORKDIR /larc/planners/MEEA/
CMD ["streamlit", "run", "app.py"]