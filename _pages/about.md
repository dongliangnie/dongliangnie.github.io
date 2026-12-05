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
  <p class="hero__tagline">Undergraduate in Computer Science and Technology at Shanghai University (2023–2027). In 2027 I will join Fudan University as a Ph.D. student, under the supervision of Professor Hao Li. My research interests lie in representation learning, world models, and large language model (LLM) post-training.</p>
  <ul class="hero__interests">
    <li>Representation Learning</li>
    <li>World Models</li>
    <li>LLM Post-training</li>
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

## Awards {#awards}

<div class="award-list">
  <div class="award-item">
    <span class="award-item__icon"><i class="fas fa-trophy" aria-hidden="true"></i></span>
    <div class="award-item__body">
      <div class="award-item__title">ICPC 50th Asia Regional Contest</div>
      <div class="award-item__detail">Nanjing &middot; Bronze Medal</div>
    </div>
  </div>
  <div class="award-item">
    <span class="award-item__icon"><i class="fas fa-trophy" aria-hidden="true"></i></span>
    <div class="award-item__body">
      <div class="award-item__title">CCPC 11th China Collegiate Programming Contest</div>
      <div class="award-item__detail">Jinan &middot; Bronze Medal</div>
    </div>
  </div>
</div>
