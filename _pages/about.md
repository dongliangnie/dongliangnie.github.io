---
permalink: /
title: "Dongliang Nie"
author_profile: true
hide_title: true
redirect_from:
  - /about/
  - /about.html
---

<div class="hero" id="about">
  <h2 class="hero__section-title">About</h2>
  <p class="hero__tagline">I am an undergraduate in Computer Science and Technology at Shanghai University (2023–2027). In 2027, I will join Fudan University as a Ph.D. student under the supervision of <a href="https://ai3.fudan.edu.cn/info/1088/1694.htm">Prof. Hao Li</a>.</p>
  <p class="hero__tagline">I also worked as a research intern in the <a href="https://github.com/intcomp">Intelligent Computing Laboratory</a> at Shanghai University, advised by <a href="https://kaizhao.net/">Prof. Kai Zhao</a>. My research interests lie in representation learning, world models, and image and video generation.</p>
  <ul class="hero__interests">
    <li>Representation Learning</li>
    <li>World Models</li>
    <li>Image and Video Generation</li>
  </ul>
</div>

## Publications {#publications}

{% for post in site.publications reversed %}
  {% include publication.html hide_image=true %}
{% endfor %}

## Education {#education}

<div class="edu-list">
  <div class="edu-item">
    <div class="edu-item__logo">
      <img class="edu-item__mark edu-item__mark--shu" src="{{ '/images/shu-emblem.png' | relative_url }}" alt="Shanghai University emblem">
    </div>
    <div class="edu-item__body">
      <div class="edu-item__school">Shanghai University</div>
      <div class="edu-item__degree">B.Eng. in Computer Science and Technology</div>
    </div>
    <div class="edu-item__period">2023 – 2027</div>
  </div>

  <div class="edu-item">
    <div class="edu-item__logo">
      <img class="edu-item__mark" src="{{ '/images/fudan-emblem.png' | relative_url }}" alt="Fudan University emblem">
    </div>
    <div class="edu-item__body">
      <div class="edu-item__school">Fudan University</div>
      <div class="edu-item__degree">Ph.D. in Computer Science and Technology</div>
    </div>
    <div class="edu-item__period">2027 – 2032 <span class="edu-item__period-note">expected</span></div>
  </div>
</div>

## Experience {#experience}

<div class="edu-list experience-list">
  <div class="edu-item experience-item">
    <div class="edu-item__logo">
      <img class="edu-item__mark edu-item__mark--shu" src="{{ '/images/shu-emblem.png' | relative_url }}" alt="Shanghai University emblem">
    </div>
    <div class="edu-item__body">
      <div class="edu-item__school">Shanghai University</div>
      <div class="edu-item__degree">Research Intern, <a href="https://github.com/intcomp">Intelligent Computing Laboratory</a></div>
      <div class="experience-item__mentor">Advised by <a href="https://kaizhao.net/">Prof. Kai Zhao</a></div>
    </div>
    <div class="edu-item__period">Nov 2025 – Jul 2026</div>
  </div>
  <div class="edu-item experience-item">
    <div class="edu-item__logo">
      <img class="edu-item__mark experience-item__mark" src="{{ '/images/coowa-logo.png' | relative_url }}" alt="COOWA logo">
    </div>
    <div class="edu-item__body">
      <div class="edu-item__school"><a href="https://www.cowarobot.com/">COOWA</a></div>
      <div class="edu-item__degree">Research Intern, World Models</div>
      <div class="experience-item__mentor">Advised by Haoyu Wang and <a href="https://scholar.google.com/citations?user=s8m-hZoAAAAJ&amp;hl=en">Pai Peng</a></div>
    </div>
    <div class="edu-item__period">Nov 2026 – Present</div>
  </div>
</div>

## Awards {#awards}

<div class="award-list">
  <div class="award-item">
    <div class="award-item__body">
      <div class="award-item__title">ICPC Asia Regional</div>
      <div class="award-item__detail">50th &middot; Nanjing &middot; Bronze Medal</div>
    </div>
  </div>
  <div class="award-item">
    <div class="award-item__body">
      <div class="award-item__title">CCPC</div>
      <div class="award-item__detail">11th &middot; Jinan &middot; Bronze Medal</div>
    </div>
  </div>
</div>

{% comment %}
{% include visitor-stats.html %}
{% endcomment %}
