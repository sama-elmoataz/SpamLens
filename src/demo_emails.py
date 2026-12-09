"""Synthetic examples; labels are intended scenarios, not hardcoded predictions."""
DEMOS = {
 'Lottery prize':('Congratulations! You won a prize','You have won the international lottery. Claim your free cash reward now. Contact the claims office today.'),
 'Normal business':('Weekly project meeting','Hi team, please review the attached agenda and confirm availability for our project meeting on Monday. Thanks.'),
 'Pharmacy promotion':('Online prescription offers','Order discounted prescription medication online. Special offer on tablets and fast delivery.'),
 'Software promotion':('Discount software','Buy Microsoft Office and Adobe Photoshop at discounted prices. Limited offer for software downloads.'),
 'Banking alert':('Urgent account verification','Your account has been suspended. Verify your account information immediately to restore access.'),
 'University reminder':('Assignment submission','Dear students, please submit your data mining assignment before Thursday and bring your project report.'),
 'Legitimate marketing':('Monthly newsletter','Our December customer newsletter includes a free webinar and an update on product availability. You can unsubscribe anytime.'),
 'Obfuscated text':('Special offer','Fr33 pr1ze! V1sit our w3bsite for a lim1ted offer.'),
 'Ambiguous short text':('Hello','Please call me.'),
 'Unknown vocabulary':('','qzxqzxqzx vvvqzzppqq zzqqzzxx'),
}
SIM_DEMOS = {
 'Similar spam campaigns':[('Prize A','claim your free cash prize today'),('Prize B','win a free prize and claim your cash reward'),('Meeting','review the project meeting agenda'),('Reward','claim your lottery cash reward')],
 'Word normalization':[('A','customers are receiving discounted offers'),('B','customer receives discount offer'),('C','we received the report')],
 'Word order':[('A','free prize claim today'),('B','today claim prize free'),('C','claim free prize today')],
}
