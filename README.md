# Project-Starlight — v1.0.0

طبقه‌بندی اجرام آسمانی SDSS17 با Principal Component Analysis (PCA) و Gaussian Naive Bayes (GNB).

## ساختار پروژه

| مسیر | مسئولیت |
|---|---|
| [docs/PROJECT-SPEC.md](docs/PROJECT-SPEC.md) | مشخصات پروژه و معیارهای پذیرش |
| [submission/starter_code.py](submission/starter_code.py) | برنامه مستقل داوری I/O با ده بلوک B01–B10؛ تنها کتابخانه استاندارد پایتون |
| [tests/](tests/) | 31 آزمون واحد، عددی، حالت مرزی و ورودی/خروجی |
| [analysis/run_analysis.py](analysis/run_analysis.py) | پاک‌سازی، تقسیم گروهی، تحلیل PCA، GNB، مقایسه مرجع و تولید نمودار |
| [data/README.md](data/README.md) | منبع و آماده‌سازی داده خام |
| [results/analysis.json](results/analysis.json) | تمام نتایج ماشین‌خوان، از جمله ماتریس‌های درهم‌ریختگی |
| [results/metrics.csv](results/metrics.csv) و [results/loadings.csv](results/loadings.csv) | معیارهای ارزیابی و بارگذاری‌ها |
| [figures/](figures/) | شش شکل تحلیل |
| [report/report.pdf](report/report.pdf) | گزارش فنی فارسی، 8 صفحه |
| [report/report.html](report/report.html) | منبع قابل ویرایش گزارش |

## اجرا و آزمون

Python 3.13.5 محیط آزموده‌شده است. برنامه داوری مستقل است و به نصب وابستگی نیاز ندارد. از ریشه مخزن:

```bash
python -m unittest discover -s tests -v
python submission/starter_code.py < input.txt
```

برنامه داوری با نمونه صورت‌مسئله و 31 آزمون محلی بررسی شده است؛ هنوز در سامانه Quera ارسال یا داوری نشده است.

## بازتولید تحلیل

فایل `archive.zip` ارسالی (حاوی `star_classification.csv`) را در پوشه ریشه قرار دهید یا مسیر CSV را به `--data` بدهید. داده خام و فایل صورت‌مسئله در مخزن عمومی ثبت نشده‌اند. راهنمای داده را ببینید. SHA-256 فایل CSV: `faefcad9b950309282024dd351289ee14ae30f65a7b2ef32c9fa442da9dbe585`.

```bash
python -m venv .venv
# activate environment according to your operating system
python -m pip install -r requirements.txt
python analysis/run_analysis.py --data archive.zip
python -m weasyprint report/report.html report/report.pdf
```

برای بازسازی PDF، WeasyPrint و کتابخانه‌های سیستمی آن و فونت Noto Sans Arabic و DejaVu Sans لازم‌اند. گزارش HTML حاوی متن تفسیری و اعداد ثبت‌شده همین اجرای مشخص است؛ در صورت تغییر آزمایش، متن و جدول‌ها نیز باید بازبینی شوند. اجرای تحلیل نتایج و شکل‌ها را بازتولید می‌کند.

## نتایج آزمایش ثبت‌شده

داده پاک: 99,999 رکورد؛ آموزش: 79,999؛ آزمون: 20,000؛ همپوشانی گروه obj_ID: صفر؛ بذر: 42. تمام هشت مقدار k از یک تقسیم ثابت استفاده می‌کنند.

| مدل / معیار | نتیجه |
|---|---:|
| Scree elbow | k=2؛ 70.51% واریانس |
| حفظ حداقل 95% واریانس | k=5؛ 98.38% واریانس |
| بهترین مشاهده در میان PCA با prior تجربی | k=6؛ Accuracy 83.37%؛ Macro-F1 80.09% |
| GNB بدون PCA | Accuracy 91.98%؛ Macro-F1 91.13% |

بهترین k از نظر عملکرد آزمون یک نتیجه توصیفی است، نه انتخاب مدل با اعتبارسنجی مستقل. برای انتخاب مدل استقرار، اعتبارسنجی گروهی روی آموزش و آزمون نهایی دست‌نخورده لازم است. توضیح تصمیم‌های مرزی، محدودیت‌ها و منابع در گزارش آمده است.

## مجوز

[LICENSE](LICENSE)
