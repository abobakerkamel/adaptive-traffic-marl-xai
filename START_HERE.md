# ابدأ من هنا

## تشغيل سريع (دقيقة واحدة)
1. فُكّ الـ ZIP في أي مكان (مفيش مشكلة لو المسار فيه مسافات).
2. دوس مرتين على **`Start_Demo.cmd`** → المتصفح هيفتح العرض ثلاثي الأبعاد (مايل) من غير إنترنت ولا تثبيت أي حاجة.

> **مهم:** النتائج الحقيقية (محاكاة SUMO + تدريب الخوارزميات) لسه ما اتولّدتش جوه الـ ZIP.
> لحد ما تولّدها، `Start_Demo.cmd` بيفتح **معاينة للواجهة** ببيانات تجريبية عليها شريط أحمر "FIXTURE" — دي مش نتائج ومينفعش تتسلّم.

> لتشغيل المشروع على جهاز تاني ونقل النتايج لجهازك: اتبع **`STEPS.txt`** (خطوات كاملة بالترتيب). الأوامر: `Pack_Results.cmd final` على الجهاز التاني، و`Import_Results.cmd Results_final.zip` على جهازك.

> تقرير Phase 3 من النتايج: `Make_Report.cmd final` بيكتب `data\final\report_phase3.md` (وPDF لو التصدير متاح). كل الأرقام فيه بتتحسب من `summary.json` و`runs.csv` والـreplays.

## توليد النتائج الحقيقية (مرة واحدة)
1. ثبّت Python 3.11 أو أحدث (من python.org، علّم على Add to PATH).
2. دوس مرتين على **`Setup_Full_Local.cmd`** (محتاج إنترنت مرة واحدة: بينزّل المكتبات و SUMO من pip). البيئة بتتحط في مسار قصير `%LOCALAPPDATA%\ATv` عشان حد المسارات الطويلة في ويندوز؛ لو عندك فولدر `runtime\venv` قديم من محاولة فاشلة امسحه.
3. دوس على **`Generate_Results.cmd smoke`** للتجربة السريعة (دقايق). 
   للنتائج الكاملة: `Generate_Results.cmd phase2` ثم `Generate_Results.cmd final` (ساعات على CPU، بيكمل من حيث وقف لو اتقفل).
   `final` = Q-Learning وSARSA وPPO مقابل Fixed-Time، على light وbalanced وrush **وsurge**، بعقوبة تبديل 0.1 وPPO بـentropy 0.05 و10 epochs. سيناريو surge والعقوبة وإعدادات PPO إضافات تكميلية خارج المواصفات الأصلية وبتتعلّم كده في التقرير. الميزانية 30000 قرار موزّعة على السيناريوهات الأربعة. الديمو بيصدّر الخمس سيناريوهات (light وbalanced وrush وsurge وmixed). شغّله بـ`Generate_Results.cmd final 6`.
   ملف إضافي (الديمو فيه قايمة Scenario: balanced وsurge وmixed): `Generate_Results.cmd adaptive 6` بيجرّب عقوبة تبديل + سيناريو surge (تعديل عن المواصفات، يتذكر في التقرير).
   اختبار سريع من غير تدريب: `Generate_Results.cmd mixedcheck 6` بيقيس الإشارتين الثابتتين على سيناريو الشاحنات (mixed) وsurge.
   تجربة الشبكات العصبية (PPO وA2C وMAPPO): `Generate_Results.cmd neuralcheck 6` (حوالي 35-45 دقيقة)، بتختبر ليه PPO بيطلع زي الإشارة 15 ثانية.
   تأكيد PPO على 3 بذور تدريب: `Generate_Results.cmd ppocheck 6` (حوالي 35-45 دقيقة).
   لو الديمو وقف بخطأ في الآخر (والنتايج اتكتبت): `Build_Demo.cmd اسم_البروفايل` بيعيد بناء الديمو بس، من غير إعادة التقييم.
   الديمو: اختار Time (Day/Dusk/Night) وView (Isometric/High/Low/Top) وQuality (الافتراضي Medium)، وزر Follow بيتتبّع العربية اللي اخترتها، وزر XAI overlay بيبيّن المحور الأخضر المختار ونسب أهمية كل مدخل.
4. بعدها `Start_Demo.cmd` هيفتح العرض بنتائجك الحقيقية.

## التشغيل المحلي الكامل
- **`Start_Full_Local.cmd`** يشغّل السيرفر على `127.0.0.1` ويفتح الواجهة، وفيها خانة "New run" لمحاكاة SUMO حقيقية قصيرة (300 ثانية) بالـ checkpoints الموجودة.
- **`Stop_Local.cmd`** يقفل السيرفر اللي اتفتح من الفولدر ده بس.

## Visual Studio / VS Code
- Visual Studio: File → Open → Folder، اختار الفولدر، من قايمة التشغيل اختار "1. Demo (offline)" أو "2. Full Local" واضغط Run.
- VS Code: افتح `AdaptiveTraffic.code-workspace` ثم Terminal → Run Task.

## لو حصلت مشكلة
| المشكلة | الحل |
|---|---|
| `Python not found` | ثبّت Python 3.11+ ثم `Setup_Full_Local.cmd` |
| `No such file or directory ... site-packages\sumo\tools...` أثناء Setup | مسار طويل: استخدم النسخة الجديدة من Setup (بتبني البيئة في مسار قصير) وفُكّ الـ ZIP في مسار قصير زي `C:\AT` |
| `netconvert/sumo not found` | `Setup_Full_Local.cmd` (بينزّل eclipse-sumo) أو ثبّت SUMO وحط `SUMO_HOME` |
| البورت مشغول | الـ launcher بيختار أول بورت فاضي من 8000 لـ 8020 لوحده |
| الصفحة بيضا / WebGL | العارض بيستخدم Canvas 2D أصلاً؛ جرّب Quality = Low و View = Top-down |
| عايز تفحص كل حاجة | `%LOCALAPPDATA%\ATv\Scripts\python -m traffic_rl doctor` (بعد ما تضبط PYTHONPATH على `source\src`) (بيقولك الناقص وإزاي تصلحه) |

## تعديل الكود
الكود في `source\`: `src\traffic_rl` (البايثون)، `web\viewer.html` (العارض)، `configs\*.toml` (إعدادات التدريب والتقييم)، `tests\` (الاختبارات: `python -m pytest -q` من داخل `source`).
