---
permalink: /
title: "Dongliang Nie"
author_profile: true
hide_title: true
redirect_from:
  - /about/
  - /about.html
---

<div class="hero">
  <p class="hero__eyebrow">Computer Science &middot; Shanghai University</p>
  <h1 class="hero__title">Dongliang Nie</h1>
  <p class="hero__tagline">Undergraduate in Computer Science and Technology at Shanghai University (2023–2027). In 2027 I will join Fudan University as a Ph.D. student, under the supervision of Professor Hao Li. My research interests lie in representation learning, world models, and large language model (LLM) post-training.</p>
  <ul class="hero__interests">
    <li>Representation Learning</li>
    <li>World Models</li>
    <li>LLM Post-training</li>
  </ul>
  <div class="hero__actions">
    <a class="hero__btn hero__btn--primary" href="mailto:niedongliang1217@shu.edu.cn"><i class="fas fa-envelope" aria-hidden="true"></i>Email</a>
    <a class="hero__btn" href="https://scholar.google.com/citations?user=1VIUUqAAAAAJ&hl=en&authuser=1"><i class="ai ai-google-scholar" aria-hidden="true"></i>Google Scholar</a>
    <a class="hero__btn" href="https://github.com/dongliangnie"><i class="fab fa-github" aria-hidden="true"></i>GitHub</a>
    <a class="hero__btn" href="https://www.zhihu.com/people/ndl-39/posts"><i class="fab fa-zhihu" aria-hidden="true"></i>Zhihu</a>
    <a class="hero__btn" href="https://www.xiaohongshu.com/user/profile/651ec553000000002402c71a?xsec_token=YBzfz2aCuszfogn3VU7G_Pp6b0HMUOof8uwJ4rqbRgSV0%3D&xsec_source=app_share&xhsshare=WeixinSession&shareRedId=ODszRUY6OTw2NzUyOTgwNjg3OTlHPDdK&apptime=1795445184&share_id=007ae286c4ad4840801a383636e20b97&share_channel=wechat&track_code=2y537wWdthO"><img class="social-logo-icon" src="{{ '/images/xiaohongshu.svg' | relative_url }}" alt="" aria-hidden="true">Xiaohongshu</a>
  </div>
</div>

## Publications

{% for post in site.publications reversed %}
  {% include publication.html %}
{% endfor %}

## Education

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

## Awards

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

## Contact

<div class="contact-list">
  <a class="contact-item" href="mailto:niedongliang1217@shu.edu.cn">
    <span class="contact-item__icon"><i class="fas fa-envelope" aria-hidden="true"></i></span>
    <span class="contact-item__label">Email</span>
    <span class="contact-item__value">niedongliang1217@shu.edu.cn</span>
    <i class="fas fa-arrow-up-right-from-square contact-item__arrow" aria-hidden="true"></i>
  </a>
  <a class="contact-item" href="https://github.com/dongliangnie">
    <span class="contact-item__icon"><i class="fab fa-github" aria-hidden="true"></i></span>
    <span class="contact-item__label">GitHub</span>
    <span class="contact-item__value">github.com/dongliangnie</span>
    <i class="fas fa-arrow-up-right-from-square contact-item__arrow" aria-hidden="true"></i>
  </a>
</div>
