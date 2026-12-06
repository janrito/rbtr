# Paraphrase report

LLM-generated concept queries: natural-language descriptions
of what each symbol does, without using identifier names.
These test vocabulary mismatch — the failure mode where a
developer searches with different words than the code uses.

## Summary

| metric          | value                                         |
| --------------- | --------------------------------------------- |
| model           | `openai-chat:deepseek/deepseek-v4-flash-0731` |
| concept queries | 2126                                          |

## Per repo

| slug               | n   |
| ------------------ | --- |
| anthropics__skills | 523 |
| astral-sh__uv      | 488 |
| badlogic__pi-mono  | 380 |
| django__django     | 446 |
| rbtr__rbtr         | 289 |

## Per language

| language   | n   |
| ---------- | --- |
| python     | 470 |
| typescript | 294 |
| javascript | 242 |
| bash       | 211 |
| css        | 154 |
| markdown   | 142 |
| rust       | 124 |
| json       | 114 |
| html       | 86  |
| rst        | 64  |
| yaml       | 45  |
| toml       | 43  |
| sql        | 34  |
| plaintext  | 30  |
| java       | 28  |
| ruby       | 23  |
| go         | 22  |

## Examples

Randomly sampled symbols showing the source code (LLM input)
and the generated concept query (LLM output).

### `js-repo-pjax-container` (`django__django`)

````html
<div id="js-repo-pjax-container" class="container context-loader-container" data-pjax-container>



  <div class="commit full-commit ">
    <a href="/django/django/tree/d7504a3d7b8645bdb979bab7ded0e9a9b6dccd0e" class="browse-button" title="Browse the code at this point in the history" rel="nofollow">Browse code</a>

      <p class="commit-title">
        Improved regex in strip_tags
      </p>

      <div class="commit-desc"><pre>Thanks Pablo Recio for the report. Refs #19237.</pre></div>

    <div class="commit-meta clearfix">
      <span class="sha-block">commit <span class="sha js-selectable-text">d7504a3d7b8645bdb979bab7ded0e9a9b6dccd0e</span></span>

      <span class="sha-block" data-pjax>
        1 parent

          <a href="/django/django/commit/afa3e1633431137f4e76c7efc359b579f4d9c08e" class="sha" data-hotkey="p">afa3e16</a>
      </span>

      <div class="authorship">
        <img class="gravatar" height="24" src="https://secure.gravatar.com/avatar/cf4198670f0073174b475634964b576b?s=140&amp;d=https://a248.e.akamai.net/assets.github.com%2Fimages%2Fgravatars%2Fgravatar-user-420.png" width="24" />
        <span class="author-name"><a href="/claudep" rel="author">claudep</a></span>
        authored <time class="js-relative-date" datetime="2013-02-06T12:20:43-08:00" title="2013-02-06 12:20:43">February 06, 2013</time>

      </div>
    </div>
  </div>

    <a name="diff-stat"></a>

<div id='toc' class="details-collapse js-details-container ">
  <p class="explain">
    <span class="mini-icon mini-icon-diff"></span>Showing <strong>2 changed files</strong>
    with <strong>2 additions</strong>
    and <strong>1 deletion</strong>.
  <a href="#" class="minibutton show-diff-stats js-details-target">Show Diff Stats</a>
  <a href="#" class="minibutton hide-diff-stats js-details-target">Hide Diff Stats</a></p>

  <ol class="content collapse js-transitionable">
    <li>
      <span class="diffstat">
          <a href="#diff-0" class="tooltipped leftward" title="1 addition &amp; 1 deletion">
            2
            <span class="diffstat-bar"> <i class='plus'>&#xf053;</i><i class='minus'>&#xf053;</i>&#xf053;&#xf053;&#xf053; </span>
          </a>
      </span>
      <span class='mini-icon mini-icon-modified' title='modified'></span> <a href="#diff-0">django/utils/html.py</a>
    </li>
    <li>
      <span class="diffstat">
          <a href="#diff-1" class="tooltipped leftward" title="1 addition &amp; 0 deletions">
            1
            <span class="diffstat-bar"> <i class='plus'>&#xf053;</i>&#xf053;&#xf053;&#xf053;&#xf053; </span>
          </a>
      </span>
      <span class='mini-icon mini-icon-modified' title='modified'></span> <a href="#diff-1">tests/regressiontests/utils/html.py</a>
    </li>
  </ol>
</div>


<div id="files" class="diff-view commentable">
    <div id="diff-0" class="file js-details-container">
      <div class="meta" data-path="django/utils/html.py">
        <div class="info">
            <span class="diffstat tooltipped rightward" title="1 addition &amp; 1 deletion">2 <span class="diffstat-bar"><i class='plus'>&#xf053;</i><i class='minus'>&#xf053;</i>&#xf053;&#xf053;&#xf053;</span></span>

          <span class="js-selectable-text css-truncate css-truncate-target" title="django/utils/html.py">
            django/utils/html.py
          </span>

        </div>
        <div class="actions">
          <span class="show-inline-notes">
            <label>
              <input type="checkbox" checked="checked" class="js-show-inline-comments-toggle">
              show inline notes
            </label>
          </span>
          <div class="button-group">
              <a href="/django/django/blob/d7504a3d7b8645bdb979bab7ded0e9a9b6dccd0e/django/utils/html.py" class="minibutton" rel="nofollow">View file @ <code>d7504a3</code></a>
          </div>
        </div>
      </div>

          <div class="data highlight ">
            <table class="diff-table">
                <tr id="django-utils-html-py-P0" data-position='0'>
                  <td id="L0L32" class="line_numbers linkable-line-number">
                    <span class="line-number-content">...</span>
                  </td>
                  <td id="L0R32" class="line_numbers linkable-line-number">
                    <span class="line-number-content">...</span>
                  </td>
                  <td class="gc diff-line line">
                      <b class="add-bubble mini-icon mini-icon-add-comment" data-remote="/django/django/commit_comment/form?commit_id=d7504a3d7b8645bdb979bab7ded0e9a9b6dccd0e&amp;path=django/utils/html.py&amp;position=0&amp;line=32"></b>
                    @@&nbsp;-33,7&nbsp;+33,7&nbsp;@@
                  </td>
                </tr>
                <tr id="django-utils-html-py-P1" data-position='1'>
                  <td id="L0L33" class="line_numbers linkable-line-number">
                    <span class="line-number-content">33</span>
                  </td>
                  <td id="L0R33" class="line_numbers linkable-line-number">
                    <span class="line-number-content">33</span>
                  </td>
                  <td class=" diff-line line">
                      <b class="add-bubble mini-icon mini-icon-add-comment" data-remote="/django/django/commit_comment/form?commit_id=d7504a3d7b8645bdb979bab7ded0e9a9b6dccd0e&amp;path=django/utils/html.py&amp;position=1&amp;line=33"></b>
                    &nbsp;html_gunk_re&nbsp;=&nbsp;re.compile(r&#39;(?:&lt;br&nbsp;clear=&quot;all&quot;&gt;|&lt;i&gt;&lt;\/i&gt;|&lt;b&gt;&lt;\/b&gt;|&lt;em&gt;&lt;\/em&gt;|&lt;strong&gt;&lt;\/strong&gt;|&lt;\/?smallcaps&gt;|&lt;\/?uppercase&gt;)&#39;,&nbsp;re.IGNORECASE)
                  </td>
                </tr>
                <tr id="django-utils-html-py-P2" data-position='2'>
                  <td id="L0L34" class="line_numbers linkable-line-number">
                    <span class="line-number-content">34</span>
                  </td>
                  <td id="L0R34" class="line_numbers linkable-line-number">
                    <span class="line-number-content">34</span>
                  </td>
                  <td class=" diff-line line">
                      <b class="add-bubble mini-icon mini-icon-add-comment" data-remote="/django/django/commit_comment/form?commit_id=d7504a3d7b8645bdb979bab7ded0e9a9b6dccd0e&amp;path=django/utils/html.py&amp;position=2&amp;line=34"></b>
                    &nbsp;hard_coded_bullets_re&nbsp;=&nbsp;re.compile(r&#39;((?:&lt;p&gt;(?:%s).*?[a-zA-Z].*?&lt;/p&gt;\s*)+)&#39;&nbsp;%&nbsp;&#39;|&#39;.join([re.escape(x)&nbsp;for&nbsp;x&nbsp;in&nbsp;DOTS]),&nbsp;re.DOTALL)
                  </td>
                </tr>
                <tr id="django-utils-html-py-P3" data-position='3'>
                  <td id="L0L35" class="line_numbers linkable-line-number">
                    <span class="line-number-content">35</span>
                  </td>
                  <td id="L0R35" class="line_numbers linkable-line-number">
                    <span class="line-number-content">35</span>
                  </td>
                  <td class=" diff-line line">
                      <b class="add-bubble mini-icon mini-icon-add-comment" data-remote="/django/django/commit_comment/form?commit_id=d7504a3d7b8645bdb979bab7ded0e9a9b6dccd0e&amp;path=django/utils/html.py&amp;position=3&amp;line=35"></b>
                    &nbsp;trailing_empty_content_re&nbsp;=&nbsp;re.compile(r&#39;(?:&lt;p&gt;(?:&amp;nbsp;|\s|&lt;br&nbsp;\/&gt;)*?&lt;/p&gt;\s*)+\Z&#39;)
                  </td>
                </tr>
                <tr id="django-utils-html-py-P4" data-position='4'>
                  <td id="L0L36" class="line_numbers linkable-line-number">
                    <span class="line-number-content">36</span>
                  </td>
                  <td id="L0R35" class="line_numbers linkable-line-number empty-cell">
                    <span class="line-number-content">&nbsp;</span>
                  </td>
                  <td class="gd diff-line line">
                      <b class="add-bubble mini-icon mini-icon-add-comment" data-remote="/django/django/commit_comment/form?commit_id=d7504a3d7b8645bdb979bab7ded0e9a9b6dccd0e&amp;path=django/utils/html.py&amp;position=4&amp;line=36"></b>
                    -strip_tags_re&nbsp;=&nbsp;re.compile(r&#39;&lt;/?\S([^=<span class="x"></span>]*=(\s*&quot;[^&quot;]*&quot;|\s*\&#39;[^\&#39;]*\&#39;|\S*)|[^&gt;])*?&gt;&#39;,&nbsp;re.IGNORECASE)
                  </td>
                </tr>
                <tr id="django-utils-html-py-P5" data-position='5'>
                  <td id="L0L36" class="line_numbers linkable-line-number empty-cell">
                    <span class="line-number-content">&nbsp;</span>
                  </td>
                  <td id="L0R36" class="line_numbers linkable-line-number">
                    <span class="line-number-content">36</span>
                  </td>
                  <td class="gi diff-line line">
                      <b class="add-bubble mini-icon mini-icon-add-comment" data-remote="/django/django/commit_comment/form?commit_id=d7504a3d7b8645bdb979bab7ded0e9a9b6dccd0e&amp;path=django/utils/html.py&amp;position=5&amp;line=36"></b>
                    +strip_tags_re&nbsp;=&nbsp;re.compile(r&#39;&lt;/?\S([^=<span class="x">&gt;</span>]*=(\s*&quot;[^&quot;]*&quot;|\s*\&#39;[^\&#39;]*\&#39;|\S*)|[^&gt;])*?&gt;&#39;,&nbsp;re.IGNORECASE)
                  </td>
                </tr>
                <tr id="django-utils-html-py-P6" data-position='6'>
                  <td id="L0L37" class="line_numbers linkable-line-number">
                    <span class="line-number-content">37</span>
                  </td>
                  <td id="L0R37" class="line_numbers linkable-line-number">
                    <span class="line-number-content">37</span>
                  </td>
                  <td class=" diff-line line">
                      <b class="add-bubble mini-icon mini-icon-add-comment" data-remote="/django/django/commit_comment/form?commit_id=d7504a3d7b8645bdb979bab7ded0e9a9b6dccd0e&amp;path=django/utils/html.py&amp;position=6&amp;line=37"></b>
                    &nbsp;
                  </td>
                </tr>
                <tr id="django-utils-html-py-P7" data-position='7'>
                  <td id="L0L38" class="line_numbers linkable-line-number">
                    <span class="line-number-content">38</span>
                  </td>
                  <td id="L0R38" class="line_numbers linkable-line-number">
                    <span class="line-number-content">38</span>
                  </td>
                  <td class=" diff-line line">
                      <b class="add-bubble mini-icon mini-icon-add-comment" data-remote="/django/django/commit_comment/form?commit_id=d7504a3d7b8645bdb979bab7ded0e9a9b6dccd0e&amp;path=django/utils/html.py&amp;position=7&amp;line=38"></b>
                    &nbsp;
                  </td>
                </tr>
                <tr id="django-utils-html-py-P8" data-position='8'>
                  <td id="L0L39" class="line_numbers linkable-line-number">
                    <span class="line-number-content">39</span>
                  </td>
                  <td id="L0R39" class="line_numbers linkable-line-number">
                    <span class="line-number-content">39</span>
                  </td>
                  <td class=" diff-line line">
                      <b class="add-bubble mini-icon mini-icon-add-comment" data-remote="/django/django/commit_comment/form?commit_id=d7504a3d7b8645bdb979bab7ded0e9a9b6dccd0e&amp;path=django/utils/html.py&amp;position=8&amp;line=39"></b>
                    &nbsp;def&nbsp;escape(text):
                  </td>
                </tr>
            </table>
          </div>

      <div class="file-comments-place-holder" data-path="django/utils/html.py"></div>
    </div>
    <div id="diff-1" class="file js-details-container">
      <div class="meta" data-path="tests/regressiontests/utils/html.py">
        <div class="info">
            <span class="diffstat tooltipped rightward" title="1 addition &amp; 0 deletions">1 <span class="diffstat-bar"><i class='plus'>&#xf053;</i>&#xf053;&#xf053;&#xf053;&#xf053;</span></span>

          <span class="js-selectable-text css-truncate css-truncate-target" title="tests/regressiontests/utils/html.py">
            tests/regressiontests/utils/html.py
          </span>

        </div>
        <div class="actions">
          <span class="show-inline-notes">
            <label>
              <input type="checkbox" checked="checked" class="js-show-inline-comments-toggle">
              show inline notes
            </label>
          </span>
          <div class="button-group">
              <a href="/django/django/blob/d7504a3d7b8645bdb979bab7ded0e9a9b6dccd0e/tests/regressiontests/utils/html.py" class="minibutton" rel="nofollow">View file @ <code>d7504a3</code></a>
          </div>
        </div>
      </div>

          <div class="data highlight ">
            <table class="diff-table">
                <tr id="tests-regressiontests-utils-html-py-P0" data-position='0'>
                  <td id="L1L67" class="line_numbers linkable-line-number">
                    <span class="line-number-content">...</span>
                  </td>
                  <td id="L1R67" class="line_numbers linkable-line-number">
                    <span class="line-number-content">...</span>
                  </td>
                  <td class="gc diff-line line">
                      <b class="add-bubble mini-icon mini-icon-add-comment" data-remote="/django/django/commit_comment/form?commit_id=d7504a3d7b8645bdb979bab7ded0e9a9b6dccd0e&amp;path=tests/regressiontests/utils/html.py&amp;position=0&amp;line=67"></b>
                    @@&nbsp;-68,6&nbsp;+68,7&nbsp;@@&nbsp;def&nbsp;test_strip_tags(self):
                  </td>
                </tr>
                <tr id="tests-regressiontests-utils-html-py-P1" data-position='1'>
                  <td id="L1L68" class="line_numbers linkable-line-number">
                    <span class="line-number-content">68</span>
                  </td>
                  <td id="L1R68" class="line_numbers linkable-line-number">
                    <span class="line-number-content">68</span>
                  </td>
                  <td class=" diff-line line">
                      <b class="add-bubble mini-icon mini-icon-add-comment" data-remote="/django/django/commit_comment/form?commit_id=d7504a3d7b8645bdb979bab7ded0e9a9b6dccd0e&amp;path=tests/regressiontests/utils/html.py&amp;position=1&amp;line=68"></b>
                    &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;(&#39;a&lt;p&nbsp;onclick=&quot;alert(\&#39;&lt;test&gt;\&#39;)&quot;&gt;b&lt;/p&gt;c&#39;,&nbsp;&#39;abc&#39;),
                  </td>
                </tr>
                <tr id="tests-regressiontests-utils-html-py-P2" data-position='2'>
                  <td id="L1L69" class="line_numbers linkable-line-number">
                    <span class="line-number-content">69</span>
                  </td>
                  <td id="L1R69" class="line_numbers linkable-line-number">
                    <span class="line-number-content">69</span>
                  </td>
                  <td class=" diff-line line">
                      <b class="add-bubble mini-icon mini-icon-add-comment" data-remote="/django/django/commit_comment/form?commit_id=d7504a3d7b8645bdb979bab7ded0e9a9b6dccd0e&amp;path=tests/regressiontests/utils/html.py&amp;position=2&amp;line=69"></b>
                    &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;(&#39;a&lt;p&nbsp;a&nbsp;&gt;b&lt;/p&gt;c&#39;,&nbsp;&#39;abc&#39;),
                  </td>
                </tr>
                <tr id="tests-regressiontests-utils-html-py-P3" data-position='3'>
                  <td id="L1L70" class="line_numbers linkable-line-number">
                    <span class="line-number-content">70</span>
                  </td>
                  <td id="L1R70" class="line_numbers linkable-line-number">
                    <span class="line-number-content">70</span>
                  </td>
                  <td class=" diff-line line">
                      <b class="add-bubble mini-icon mini-icon-add-comment" data-remote="/django/django/commit_comment/form?commit_id=d7504a3d7b8645bdb979bab7ded0e9a9b6dccd0e&amp;path=tests/regressiontests/utils/html.py&amp;position=3&amp;line=70"></b>
                    &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;(&#39;d&lt;a:b&nbsp;c:d&gt;e&lt;/p&gt;f&#39;,&nbsp;&#39;def&#39;),
                  </td>
                </tr>
                <tr id="tests-regressiontests-utils-html-py-P4" data-position='4'>
                  <td id="L1L70" class="line_numbers linkable-line-number empty-cell">
                    <span class="line-number-content">&nbsp;</span>
                  </td>
                  <td id="L1R71" class="line_numbers linkable-line-number">
                    <span class="line-number-content">71</span>
                  </td>
                  <td class="gi diff-line line">
                      <b class="add-bubble mini-icon mini-icon-add-comment" data-remote="/django/django/commit_comment/form?commit_id=d7504a3d7b8645bdb979bab7ded0e9a9b6dccd0e&amp;path=tests/regressiontests/utils/html.py&amp;position=4&amp;line=71"></b>
                    +&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;(&#39;&lt;strong&gt;foo&lt;/strong&gt;&lt;a&nbsp;href=&quot;http://example.com&quot;&gt;bar&lt;/a&gt;&#39;,&nbsp;&#39;foobar&#39;),
                  </td>
                </tr>
                <tr id="tests-regressiontests-utils-html-py-P5" data-position='5'>
                  <td id="L1L71" class="line_numbers linkable-line-number">
                    <span class="line-number-content">71</span>
                  </td>
                  <td id="L1R72" class="line_numbers linkable-line-number">
                    <span class="line-number-content">72</span>
                  </td>
                  <td class=" diff-line line">
                      <b class="add-bubble mini-icon mini-icon-add-comment" data-remote="/django/django/commit_comment/form?commit_id=d7504a3d7b8645bdb979bab7ded0e9a9b6dccd0e&amp;path=tests/regressiontests/utils/html.py&amp;position=5&amp;line=72"></b>
                    &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;)
                  </td>
                </tr>
                <tr id="tests-regressiontests-utils-html-py-P6" data-position='6'>
                  <td id="L1L72" class="line_numbers linkable-line-number">
                    <span class="line-number-content">72</span>
                  </td>
                  <td id="L1R73" class="line_numbers linkable-line-number">
                    <span class="line-number-content">73</span>
                  </td>
                  <td class=" diff-line line">
                      <b class="add-bubble mini-icon mini-icon-add-comment" data-remote="/django/django/commit_comment/form?commit_id=d7504a3d7b8645bdb979bab7ded0e9a9b6dccd0e&amp;path=tests/regressiontests/utils/html.py&amp;position=6&amp;line=73"></b>
                    &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;for&nbsp;value,&nbsp;output&nbsp;in&nbsp;items:
                  </td>
                </tr>
                <tr id="tests-regressiontests-utils-html-py-P7" data-position='7'>
                  <td id="L1L73" class="line_numbers linkable-line-number">
                    <span class="line-number-content">73</span>
                  </td>
                  <td id="L1R74" class="line_numbers linkable-line-number">
                    <span class="line-number-content">74</span>
                  </td>
                  <td class=" diff-line line">
                      <b class="add-bubble mini-icon mini-icon-add-comment" data-remote="/django/django/commit_comment/form?commit_id=d7504a3d7b8645bdb979bab7ded0e9a9b6dccd0e&amp;path=tests/regressiontests/utils/html.py&amp;position=7&amp;line=74"></b>
                    &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;self.check_output(f,&nbsp;value,&nbsp;output)
                  </td>
                </tr>
            </table>
          </div>

      <div class="file-comments-place-holder" data-path="tests/regressiontests/utils/html.py"></div>
    </div>
</div>


<div id="all_commit_comments">


  <h2 class="commit-comments-header">
    0 notes
    on commit <code class="commit-comments-header-sha">d7504a3</code>
    <span class="commit-comments-toggle-line-notes-wrapper"><label><input id="js-inline-comments-toggle" class="commit-comments-toggle-line-notes" type="checkbox">Show line notes below</label></span>
  </h2>
  <div id="comments" class="only-commit-comments comment-holder commit-comments">
  </div>

    <div class="discussion-bubble js-comment-container">
      <img class="discussion-bubble-avatar" height="48" src="https://secure.gravatar.com/avatar/cf4198670f0073174b475634964b576b?s=140&amp;d=https://a248.e.akamai.net/assets.github.com%2Fimages%2Fgravatars%2Fgravatar-user-420.png" width="48" />

      <form accept-charset="UTF-8" action="/django/django/commit_comment/create" method="post"><div style="margin:0;padding:0;display:inline"><input name="authenticity_token" type="hidden" value="Vbmuc30dLLFdm7POIe3xfTa4nODYc/la/wLrI1OLEOI=" /></div>
        <div class="discussion-bubble-content bubble">
          <div class="discussion-bubble-inner">
            <input type='hidden' name='commit_id' value='d7504a3d7b8645bdb979bab7ded0e9a9b6dccd0e'>


<div class="js-previewable-comment-form previewable-comment-form write-selected" data-preview-url="/preview?repository=4164482">
  <div class="comment-form-head tabnav">
    <ul class="tabnav-tabs">
      <li><a href="#write_bucket_525" class="tabnav-tab write-tab js-write-tab selected">Write</a></li>
      <li><a href="#preview_bucket_525" class="tabnav-tab preview-tab js-preview-tab">Preview</a></li>
    </ul>
    <span class="tabnav-right">
      <span class="tabnav-widget text">Comments are parsed with <a href="http://github.github.com/github-flavored-markdown/" class="gfm-help" target="_blank">GitHub Flavored Markdown</a></span>
    </span>
  </div>
  <div class="comment-form-error js-comment-form-error" style="display:none;"></div>

  <div id="write_bucket_525" class="write-content js-write-bucket js-uploadable-container upload-enabled is-default" data-model="asset">

<a href="#fullscreen_comment_body_525" class="enable-fullscreen js-enable-fullscreen tooltipped
  leftward " title="Zen Mode">
  <span class="mini-icon mini-icon-fullscreen"></span>
</a>

    <textarea name="comment[body]"
              tabindex="2"
              id="comment_body_525"
              placeholder="Leave a comment"
              class="js-comment-field js-size-to-fit input-with-fullscreen-icon"
              data-suggester="525_new_preview_suggester"
              required></textarea>


  <p class="drag-and-drop">
    <span class="default">
      Attach images by dragging &amp; dropping them or
      <input type="file" multiple="multiple" class="manual-file-chooser js-manual-file-chooser">
      <a class="manual-file-chooser-text" href="#">choose an image</a>
    </span>
    <span class="loading">
      <img alt="Octocat-spinner-32" height="16" src="https://a248.e.akamai.net/assets.github.com/images/spinners/octocat-spinner-32.gif?1338945075" width="16" /> Uploading your images now…
    </span>
    <span class="error bad-file">
      Unfortunately we don't support that file type yet. Try image files less than 5MB.
    </span>
    <span class="error bad-browser">
      This browser doesn't support image attachments.
    </span>
    <span class="error failed-request">
      Something went really wrong and we can't process that image.
    </span>
  </p>

  </div>
  <div id="preview_bucket_525" class="preview-content js-preview-bucket">

<div id="openstruct-163168300" class="js-comment comment">
  <div class="comment-header normal-comment-header">
      <img class="comment-header-gravatar" height="22" src="https://secure.gravatar.com/avatar/cf4198670f0073174b475634964b576b?s=140&amp;d=https://a248.e.akamai.net/assets.github.com%2Fimages%2Fgravatars%2Fgravatar-user-420.png" width="22" />
    <a href="/claudep" class="comment-header-author">claudep</a>
    <span class='comment-header-action-text'>
      <a href="#openstruct-163168300">
      commented
      </a>
    </span>

    <span class="comment-header-right">
      <a href="#openstruct-163168300" class="comment-header-date"><time class="js-relative-date" datetime="2013-04-01T06:45:26-07:00" title="2013-04-01 06:45:26">April 01, 2013</time></a>
    </span>
  </div> <!-- /.comment-header -->


  <div class="comment-content">
    <div class="edit-comment-hide">
      <div class="js-comment-body comment-body markdown-body " data-body-version="">
          <p>Nothing to preview</p>
      </div>
    </div>
  </div> <!-- /.comment-content -->
</div> <!-- /.comment -->

  </div>

  <div class="suggester-container">
    <div class="suggester js-navigation-container" id="525_new_preview_suggester"
         data-url="/django/django/suggestions/commit">
    </div>
  </div>
</div>

          </div>
        </div>

        <div class="form-actions">
          <div class="tip">
            <img alt="Commit_comment_tip" height="35" src="https://a248.e.akamai.net/assets.github.com/images/modules/commit/commit_comment_tip.gif?1347524281" width="95" />
            <p><strong>Tip:</strong> You can also add notes to lines in a file. Hover to the left of a line to make a note</p>
          </div>
          <button type="submit" class="button primary" tabindex="2" data-disable-invalid data-disable-with>Comment on this commit</button>
        </div>
</form>    </div><!-- /.discussion-bubble -->



</div>



<div class="thread-subscription-status clearfix">
  <span class="mega-icon mega-icon-notifications"></span>

    <div class="select-menu js-menu-container js-select-menu">

      <form accept-charset="UTF-8" action="/notifications/thread" data-autosubmit="true" data-remote="true" method="post"><div style="margin:0;padding:0;display:inline"><input name="authenticity_token" type="hidden" value="Vbmuc30dLLFdm7POIe3xfTa4nODYc/la/wLrI1OLEOI=" /></div>      <input id="repository_id" name="repository_id" type="hidden" value="4164482" />
      <input id="thread_id" name="thread_id" type="hidden" value="d7504a3d7b8645bdb979bab7ded0e9a9b6dccd0e" />
      <input id="thread_class" name="thread_class" type="hidden" value="c" />

      <span class="minibutton select-menu-button js-menu-target">
        <span class="js-select-button">
          <span class="mini-icon mini-icon-watching"></span>
          Watch thread
        </span>
      </span>

      <div class="select-menu-modal-holder js-menu-content js-navigation-container">
        <div class="select-menu-modal">
          <div class="select-menu-header">
            <span class="select-menu-title">Thread notifications</span>
            <span class="mini-icon mini-icon-remove-close js-menu-close"></span>
          </div> <!-- /.select-menu-header -->

          <div class="select-menu-list">

            <div class="select-menu-item js-navigation-item js-navigation-target selected">
              <span class="select-menu-item-icon mini-icon mini-icon-confirm"></span>
              <div class="select-menu-item-text">
                <input checked="checked" id="id_unsubscribe" name="id" type="radio" value="unsubscribe" />
                <h4>Not watching</h4>
                <span class="description">You only receive notifications for this thread if you participate or are @mentioned.</span>
                <span class="js-select-button-text hidden-select-button-text">
                  <span class="mini-icon mini-icon-watching"></span>
                  Watch thread
                </span>
              </div>
            </div> <!-- /.select-menu-item -->

            <div class="select-menu-item js-navigation-item js-navigation-target ">
              <span class="select-menu-item-icon mini-icon mini-icon-confirm"></span>
              <div class="select-menu-item-text">
                <input checked="checked" id="id_subscribe" name="id" type="radio" value="subscribe" />
                <h4>Watching</h4>
                <span class="description">Receive all notifications for this thread.</span>
                <span class="js-select-button-text hidden-select-button-text">
                  <span class="mini-icon mini-icon-unwatch"></span>
                  Unwatch thread
                </span>
              </div>
            </div> <!-- /.select-menu-item -->

            <div class="select-menu-item js-navigation-item js-navigation-target ">
              <span class="select-menu-item-icon mini-icon mini-icon-confirm"></span>
              <div class="select-menu-item-text">
                <input checked="checked" id="id_mute" name="id" type="radio" value="mute" />
                <h4>Ignoring</h4>
                <span class="description">You do not receive notifications for this thread.</span>
                <span class="js-select-button-text hidden-select-button-text">
                  <span class="mini-icon mini-icon-mute ignored"></span>
                  Stop ignoring thread
                </span>
              </div>
            </div> <!-- /.select-menu-item -->

          </div> <!-- /.select-menu-list -->
        </div> <!-- /.select-menu-modal -->
      </div> <!-- /.select-menu-modal-holder -->
</form>    </div> <!-- /.select-menu -->

    <p class="reason">You only receive notifications for this thread when you participate or are @mentioned.</p>
</div>



<!-- COMMENTS -->
<div id='diff-comment-data' style='display:none'>
</div>


        </div>
````

> **concept:** how does strip_tags handle html attributes in regex

### `load_wheel` (`astral-sh__uv`)

````rust
/// Load a wheel from a local path.
    async fn load_wheel(
        &self,
        path: &Path,
        filename: &WheelFilename,
        extension: WheelExtension,
        wheel_entry: CacheEntry,
        dist: &BuiltDist,
        hashes: HashPolicy<'_>,
    ) -> Result<LocalWheel, Error> {
        #[cfg(windows)]
        let _lock = {
            let lock_entry = wheel_entry.with_file(format!("{}.lock", filename.stem()));
            lock_entry.lock().await.map_err(Error::CacheLock)?
        };

        // Determine the last-modified time of the wheel.
        let modified = Timestamp::from_path(path).map_err(Error::CacheRead)?;

        // Attempt to read the archive pointer from the cache.
        let pointer_entry = wheel_entry.with_file(format!("{}.rev", filename.cache_key()));
        let pointer = PathArchivePointer::read_from(&pointer_entry)?;

        // Extract the archive from the pointer.
        let archive = pointer
            .filter(|pointer| pointer.is_up_to_date(modified))
            .map(PathArchivePointer::into_archive)
            .filter(|archive| archive.has_digests(hashes));

        // If the file is already unzipped, and the cache is up-to-date, return it.
        if let Some(archive) = archive {
            Ok(LocalWheel {
                dist: Dist::Built(dist.clone()),
                archive: self
                    .build_context
                    .cache()
                    .archive(&archive.id)
                    .into_boxed_path(),
                hashes: archive.hashes,
                filename: filename.clone(),
                cache: CacheInfo::from_timestamp(modified),
                build: None,
            })
        } else if hashes.is_none() {
            // Otherwise, unzip the wheel.
            let archive = Archive::new(
                self.unzip_wheel(path, wheel_entry.path(), DistRef::Built(dist))
                    .await?,
                HashDigests::empty(),
                filename.clone(),
            );

            // Write the archive pointer to the cache.
            let pointer = PathArchivePointer {
                timestamp: modified,
                archive: archive.clone(),
            };
            pointer.write_to(&pointer_entry).await?;

            Ok(LocalWheel {
                dist: Dist::Built(dist.clone()),
                archive: self
                    .build_context
                    .cache()
                    .archive(&archive.id)
                    .into_boxed_path(),
                hashes: archive.hashes,
                filename: filename.clone(),
                cache: CacheInfo::from_timestamp(modified),
                build: None,
            })
        } else {
            // If necessary, compute the hashes of the wheel.
            let file = fs_err::tokio::File::open(path)
                .await
                .map_err(Error::CacheRead)?;
            let temp_dir = tempfile::tempdir_in(self.build_context.cache().root())
                .map_err(Error::CacheWrite)?;

            // Create a hasher for each hash algorithm.
            let algorithms = hashes.algorithms();
            let mut hashers = algorithms.into_iter().map(Hasher::from).collect::<Vec<_>>();
            let mut hasher = uv_extract::hash::HashReader::new(file, &mut hashers);

            // Unzip the wheel to a temporary directory.
            let files = match extension {
                WheelExtension::Whl => {
                    uv_extract::stream::unzip(path.display(), &mut hasher, temp_dir.path())
                        .await
                        .map_err(|err| Error::Extract(filename.to_string(), err))?
                }
                WheelExtension::WhlZst => {
                    uv_extract::stream::untar_zst(&mut hasher, temp_dir.path())
                        .await
                        .map_err(|err| Error::Extract(filename.to_string(), err))?
                }
            };

            // Exhaust the reader to compute the hash.
            hasher.finish().await.map_err(Error::HashExhaustion)?;

            let hashes = hashers.into_iter().map(HashDigest::from).collect();

            // Before we make the wheel accessible by persisting it, ensure that the RECORD is
            // valid.
            validate_and_heal_record(temp_dir.path(), files.iter(), dist)
                .map_err(Error::InstallWheelError)?;

            // Persist the temporary directory to the directory store.
            let id = self
                .build_context
                .cache()
                .persist(temp_dir.keep(), wheel_entry.path())
                .await
                .map_err(Error::CacheWrite)?;

            // Create an archive.
            let archive = Archive::new(id, hashes, filename.clone());

            // Write the archive pointer to the cache.
            let pointer = PathArchivePointer {
                timestamp: modified,
                archive: archive.clone(),
            };
            pointer.write_to(&pointer_entry).await?;

            Ok(LocalWheel {
                dist: Dist::Built(dist.clone()),
                archive: self
                    .build_context
                    .cache()
                    .archive(&archive.id)
                    .into_boxed_path(),
                hashes: archive.hashes,
                filename: filename.clone(),
                cache: CacheInfo::from_timestamp(modified),
                build: None,
            })
        }
    }
````

> **concept:** load a wheel file from a local path into the cache

### `line_end` (`rbtr__rbtr`)

````json
"line_end": 380
````

> **concept:** what line number does the file end on

### `` (`django__django`)

````bash
# Ensure executable bits
````

> **concept:** how to make a script executable with file permissions

### `secondConst` (`django__django`)

````javascript
secondConst = "second"
````

> **concept:** where is the second constant value defined

### `` (`badlogic__pi-mono`)

````javascript
// Read all package.json files and build version map
````

> **concept:** How to scan all package.json files and create a dependency version map

### `_make_api_request` (`anthropics__skills`)

````python
# Shared API request function
async def _make_api_request(endpoint: str, method: str = "GET", **kwargs) -> dict:
    '''Reusable function for all API calls.'''
    async with httpx.AsyncClient() as client:
        response = await client.request(
            method,
            f"{API_BASE_URL}/{endpoint}",
            timeout=30.0,
            **kwargs
        )
        response.raise_for_status()
        return response.json()
````

> **concept:** Make a reusable HTTP API call with error handling

### `` (`badlogic__pi-mono`)

````css
--body-bg: {{BODY_BG}};
      --container-bg: {{CONTAINER_BG}};
      --info-bg: {{INFO_BG}};
    }
````

> **concept:** how are the page background and container colors configured

### `prev-outputs-section` (`anthropics__skills`)

````html
<!-- Previous Output (collapsible) -->
      <div class="section" id="prev-outputs-section" style="display:none;">
        <div class="section-header">
          <div class="grades-toggle" onclick="togglePrevOutputs()">
            <span class="arrow" id="prev-outputs-arrow">&#9654;</span>
            Previous Output
          </div>
        </div>
        <div class="grades-content" id="prev-outputs-content"></div>
      </div>
````

> **concept:** how to show or hide the previous output section in the UI

### `` (`rbtr__rbtr`)

````bash
# install dependencies
````

> **concept:** how to install project dependencies
